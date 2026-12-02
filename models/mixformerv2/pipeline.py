#!/usr/bin/env python3
"""Track one object through a video or a camera feed, and write an annotated video with a live
FPS overlay. Frames are tracked one at a time on a single AIPU core: each search crop is centred
on the previous frame's prediction.

    # a video: give the box of the target in the first frame as x,y,w,h
    python pipeline.py --variant small --video clip.mp4 --init-bbox 100,80,60,140 --out tracked.mp4

    # a camera: draw the box with the mouse when the first frame appears (needs a display)
    python pipeline.py --variant small --camera 0 --show

The FPS in the overlay is the tracker's own rate (crop, quantize, device dispatch, box decode) on
each frame; frame decoding and drawing are not included.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

import model as mf

BOX_COLOR = (0, 255, 0)
HUD_BG = (0, 0, 0)
HUD_FG = (255, 255, 255)


def draw_box(img, box, label=None):
    x, y, w, h = (int(round(v)) for v in box)
    thick = max(2, img.shape[1] // 400)
    cv2.rectangle(img, (x, y), (x + w, y + h), BOX_COLOR, thick)
    if label:
        cv2.putText(img, label, (x, max(0, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, BOX_COLOR, 2)
    return img


def draw_hud(img, lines):
    scale = max(0.5, img.shape[1] / 1600)
    th = int(32 * scale) + 6
    width = int(max(len(s) for s in lines) * 19 * scale) + 20
    cv2.rectangle(img, (10, 10), (10 + width, 14 + th * len(lines)), HUD_BG, -1)
    for i, s in enumerate(lines):
        cv2.putText(img, s, (18, 10 + th * (i + 1) - 6), cv2.FONT_HERSHEY_SIMPLEX, scale, HUD_FG, 2)
    return img


class GifWriter:
    """Collects downscaled frames and writes an animated gif with Pillow at the end."""

    def __init__(self, path, width: int, fps: float) -> None:
        self.path, self.width, self.fps, self.frames = path, width, fps, []

    def add(self, bgr) -> None:
        h, w = bgr.shape[:2]
        small = cv2.resize(bgr, (self.width, int(round(h * self.width / w))), interpolation=cv2.INTER_AREA)
        self.frames.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))

    def close(self) -> None:
        from PIL import Image

        imgs = [Image.fromarray(f).quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f in self.frames]
        imgs[0].save(self.path, save_all=True, append_images=imgs[1:], duration=int(1000 / self.fps), loop=0,
                     optimize=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", default="base", choices=mf.VARIANTS)
    p.add_argument("--artifact-dir", default=None, help="compiled model (default: compiled_artifacts/mixformerv2_<variant>_c1)")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", help="video file")
    src.add_argument("--camera", type=int, help="camera index (cv2.VideoCapture)")
    p.add_argument("--init-bbox", default=None, help="x,y,w,h of the target in the first frame")
    p.add_argument("--start-frame", type=int, default=0)
    p.add_argument("--n-frames", type=int, default=None, help="stop after this many frames")
    p.add_argument("--out", default=None, help="annotated output video (.mp4)")
    p.add_argument("--output-fps", type=float, default=None, help="output video fps (default: the source's)")
    p.add_argument("--gif", default=None, help="also write an animated gif here")
    p.add_argument("--gif-width", type=int, default=640)
    p.add_argument("--show", action="store_true", help="display the annotated frames in a window (q quits)")
    return p.parse_args()


def open_source(args):
    cap = cv2.VideoCapture(args.video if args.video else args.camera)
    if not cap.isOpened():
        raise SystemExit(f"could not open {args.video or f'camera {args.camera}'}")
    for _ in range(args.start_frame):
        cap.read()
    return cap


def main() -> None:
    args = parse_args()
    cap = open_source(args)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("no frames in the source")
    if args.init_bbox:
        init_box = [float(v) for v in args.init_bbox.split(",")]
    elif args.show:
        x, y, w, h = cv2.selectROI("select target, then ENTER", frame, showCrosshair=False)
        cv2.destroyWindow("select target, then ENTER")
        init_box = [float(x), float(y), float(w), float(h)]
    else:
        raise SystemExit("--init-bbox x,y,w,h is required for this source (or use --show to draw it)")
    if init_box[2] <= 0 or init_box[3] <= 0:
        raise SystemExit(f"empty init box {init_box}")

    backbone = mf.load_backbone(args.variant, artifact_dir=args.artifact_dir)
    tracker = mf.Tracker(backbone)
    label = "int8 Metis, 1 core"
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out_fps = args.output_fps or src_fps
    repeat = max(1, round(out_fps / src_fps))  # keep real-time duration when out_fps > src_fps
    writer = gif = None
    try:
        tracker.initialize(frame, init_box)
        for _ in range(2):  # warm-up dispatches, then restart from the init box
            tracker.track(frame)
        tracker.initialize(frame, init_box)

        rates = []
        idx = 0
        box = init_box
        while True:
            if idx > 0:
                ok, frame = cap.read()
                if not ok or (args.n_frames and idx >= args.n_frames):
                    break
                t0 = time.perf_counter()
                box = tracker.track(frame)
                rates.append(1.0 / (time.perf_counter() - t0))
            canvas = draw_box(frame.copy(), box)
            if rates:
                hud = [f"MixFormerV2-{args.variant} {label}",
                       f"{rates[-1]:6.1f} FPS   avg {np.mean(rates):6.1f}"]
            else:
                hud = [f"MixFormerV2-{args.variant} {label}", "init"]
            draw_hud(canvas, hud)
            if args.out:
                if writer is None:
                    h, w = canvas.shape[:2]
                    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h))
                for _ in range(repeat):
                    writer.write(canvas)
            if args.gif:
                gif = gif or GifWriter(args.gif, args.gif_width, src_fps)
                gif.add(canvas)
            if args.show:
                cv2.imshow("MixFormerV2", canvas)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            idx += 1
    finally:
        backbone.release()
        cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()
    if gif is not None:
        gif.close()
    if rates:
        r = np.array(rates)
        print(f"{idx} frames, {label}: tracker FPS mean {r.mean():.1f} (min {r.min():.1f}, max {r.max():.1f})")
    for path in (args.out, args.gif):
        if path:
            print(f"wrote {Path(path).resolve()}")


if __name__ == "__main__":
    main()
