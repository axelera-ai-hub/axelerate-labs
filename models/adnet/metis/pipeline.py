#!/usr/bin/env python3
"""Lane detection on a dashcam video or a camera feed: every frame goes through ADNet-R18 on
Metis and the detected lanes (up to 5) are drawn on the frame.

    python pipeline.py --video drive.mp4 --out lanes.mp4
    python pipeline.py --video drive.mp4 --crop 0,420,1280,200 --out lanes.mp4 --gif lanes.gif
    python pipeline.py --camera 0 --show

`--crop x,y,w,h` is the road region the model sees, in frame pixels: from just below the horizon
to just above the bonnet, full width. It is resized to the 800x320 network input. The default
fits a 1280x720 dashcam frame with the horizon a little above the middle; set it for your camera
(`--show-crop` draws it). x, y and w must be even and h a multiple of 4.

Frames are independent, so several are in flight at once (`--in-flight`), spread over the 4 AIPU
cores: the backbone on 2 cores, the start-point heads and the ROI head on 1 core each. The FPS in
the summary line (and, with --show-fps, on the frames) is the end-to-end rate: video decoding, the
road crop, the model, the host steps between the three compiled models, lane NMS and, with --out,
--gif or --show, drawing and writing the output. The overlay shows no FPS by default: the host steps
make this pipeline's rate much lower than the model's (README, Performance), and the pipeline is a
demonstration, not optimized.
"""

from __future__ import annotations

import argparse
import collections
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np

import model as adnet

FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_hud(img, lines) -> None:
    """Text lines on a solid box, top left, so they stay readable on a light road."""
    s = img.shape[1] / 1280
    fs, th, row = 0.9 * s, max(1, round(2 * s)), round(38 * s)
    width = max(cv2.getTextSize(t, FONT, fs, th)[0][0] for t in lines) + round(28 * s)
    cv2.rectangle(img, (0, 0), (width, round(12 * s) + row * len(lines)), (0, 0, 0), -1)
    for i, t in enumerate(lines):
        cv2.putText(img, t, (round(14 * s), round(6 * s) + row * (i + 1) - round(10 * s)), FONT, fs,
                    (255, 255, 255), th, cv2.LINE_AA)


class Writer(threading.Thread):
    """Encodes the output video off the main loop."""

    def __init__(self, path, fps, size):
        super().__init__(daemon=True)
        self.q: queue.Queue = queue.Queue(maxsize=64)
        self.vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        self.start()

    def run(self):
        while (f := self.q.get()) is not None:
            self.vw.write(f)
        self.vw.release()

    def close(self):
        self.q.put(None)
        self.join()


def make_gif(video: Path, gif: str, width: int = 960, seconds: float | None = None) -> None:
    """Annotated video -> GIF (5 fps, 64-colour palette), with ffmpeg; the first `seconds` only if given."""
    if not shutil.which("ffmpeg"):
        raise SystemExit("--gif needs ffmpeg on PATH")
    vf = (f"fps=5,scale={width}:-2:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];"
          "[b][p]paletteuse=dither=none")
    trim = ["-t", str(seconds)] if seconds else []
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *trim, "-i", str(video), "-vf", vf, gif], check=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", help="video file")
    src.add_argument("--camera", type=int, help="camera index (cv2.VideoCapture)")
    p.add_argument("--crop", default=",".join(map(str, adnet.DEFAULT_CROP)),
                   help="road region x,y,w,h in frame pixels (default: %(default)s, for 1280x720)")
    p.add_argument("--show-crop", action="store_true", help="draw the road region the model sees")
    p.add_argument("--anchors", type=int, default=100, choices=adnet.ANCHORS,
                   help="lane start points kept per frame: 100 (default, faster) or 500 (as the original model)")
    p.add_argument("--in-flight", type=int, default=adnet.IN_FLIGHT, help="frames in the pipeline at once")
    p.add_argument("--n-frames", type=int, default=None, help="stop after this many frames")
    p.add_argument("--artifact-dir", default=None, help="compiled model (default: compiled_artifacts/adnet_r18_metis)")
    p.add_argument("--out", default=None, help="annotated output video (.mp4)")
    p.add_argument("--gif", default=None, help="annotated output GIF (needs ffmpeg)")
    p.add_argument("--gif-width", type=int, default=960, help="GIF width in pixels")
    p.add_argument("--show", action="store_true", help="display the annotated frames in a window (q quits)")
    p.add_argument("--show-fps", action="store_true", help="also draw the end-to-end FPS on the frames")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    try:
        crop = adnet.check_crop(args.crop.split(","))
    except ValueError as e:
        raise SystemExit(f"--crop: {e}")

    if args.video:
        if not Path(args.video).is_file():
            raise SystemExit(f"{args.video} not found")
        from axelera.runtime import cv

        cap = cv2.VideoCapture(args.video)
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()

        def source():  # decoded frames (I420), cropped on their planes by model.RoadCrop
            with cv.create_source(args.video) as src:
                yield from src
    else:
        cap = cv2.VideoCapture(args.camera)
        if not cap.isOpened():
            raise SystemExit(f"could not open camera {args.camera}")
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0

        def source():  # BGR frames
            try:
                while (f := cap.read())[0]:
                    yield f[1]
            finally:
                cap.release()

    t_in: collections.deque = collections.deque()

    def frames():
        for i, f in enumerate(source()):
            if args.n_frames is not None and i >= args.n_frames:
                return
            t_in.append(time.perf_counter())
            yield f

    det = adnet.load_model(args.artifact_dir, crop=crop, anchors=args.anchors)
    title = f"ADNet-R18 int8 {adnet.ACCELERATOR}, {adnet.CORES} cores"
    out_video = args.out
    tmp = None
    if args.gif and not out_video:
        tmp = tempfile.TemporaryDirectory()
        out_video = str(Path(tmp.name) / "run.mp4")
    draw = bool(out_video or args.show)
    writer, lats, win = None, [], collections.deque(maxlen=60)
    n, fps = 0, 0.0
    t_first = t_last = 0.0  # the clock starts at the first result: the models load on the first frame
    try:
        for img, lanes in det.stream(frames(), in_flight=args.in_flight):
            now = t_last = time.perf_counter()
            t_first = t_first or now
            lats.append((now - t_in.popleft()) * 1e3)
            win.append(now)
            if len(win) > 1:
                fps = (len(win) - 1) / (win[-1] - win[0])
            n += 1
            if not draw:
                continue
            frame = img if isinstance(img, np.ndarray) else np.array(img.convert("bgr").to_numpy(), np.uint8)
            if args.show_crop:
                x, y, w, h = crop
                cv2.rectangle(frame, (x, y), (x + w - 1, y + h - 1), (200, 200, 200), 1)
            adnet.draw_lanes(frame, lanes, thickness=max(2, round(5 * frame.shape[1] / 1280)))
            draw_hud(frame, [title, f"{fps:.1f} FPS end to end"] if args.show_fps else [title])
            if out_video:
                if writer is None:
                    writer = Writer(out_video, fps_in, (frame.shape[1], frame.shape[0]))
                writer.q.put(frame)
            if args.show:
                cv2.imshow("ADNet", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        det.release()
        if writer is not None:
            writer.close()
        if args.show:
            cv2.destroyAllWindows()
    if n > 1:
        warm = np.array(lats[min(len(lats) - 1, 32):])  # the first frames wait for the model load
        note = "drawing and writing included" if draw else "no drawing"
        print(f"frames {n}  e2e FPS {(n - 1) / (t_last - t_first):.1f}  latency p50 {np.percentile(warm, 50):.1f} ms  "
              f"p99 {np.percentile(warm, 99):.1f} ms  in flight {args.in_flight}  anchors {args.anchors}  ({note})")
    if args.out:
        print(f"wrote {Path(args.out).resolve()}")
    if args.gif:
        make_gif(Path(out_video), args.gif, args.gif_width)
        print(f"wrote {Path(args.gif).resolve()}")
    if tmp is not None:
        tmp.cleanup()


if __name__ == "__main__":
    main()
