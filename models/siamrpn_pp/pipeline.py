#!/usr/bin/env python3
"""Track one object through a video or a camera feed with SiamRPN++, and write an annotated video.
The template encoder, search encoder and cross-correlation head all run
in int8 on Metis. Frames are tracked one at a time on a single AIPU core: each search crop is
centred on the previous frame's result.

    # a video: give the box of the target in the first frame as x,y,w,h
    python pipeline.py --video clip.mp4 --init-bbox 400,300,80,60 --out tracked.mp4

    # a camera: draw the box with the mouse when the first frame appears (needs a display)
    python pipeline.py --camera 0 --show

    # search for the target again after it has been lost (occlusion, leaving the frame)
    python pipeline.py --video clip.mp4 --init-bbox 400,300,80,60 --redetect --out tracked.mp4

The tracker's own rate (crop, quantize, device dispatches, box decode; frame decoding, drawing and
encoding not included) is printed at the end; with --show-fps it is also drawn on each frame.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

import model as sm

COLORS = {sm.TRACKING: (0, 255, 0), sm.LOW_CONF: (0, 165, 255), sm.SEARCHING: (0, 0, 255)}
HUD_BG = (0, 0, 0)
HUD_FG = (255, 255, 255)


def draw_result(img, res):
    color = COLORS[res.state]
    thick = max(2, img.shape[1] // 400)
    for sx, sy, sw, sh in res.search_boxes:
        cv2.rectangle(img, (int(sx), int(sy)), (int(sx + sw), int(sy + sh)), color, 1, cv2.LINE_AA)
    x, y, w, h = (int(round(v)) for v in res.bbox)
    cv2.rectangle(img, (x, y), (x + w, y + h), color, thick, cv2.LINE_AA)
    label = f"{res.state} {res.score:.2f}"
    scale = max(0.5, img.shape[1] / 1800)
    (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    y0 = max(lh + 10, y)
    cv2.rectangle(img, (x, y0 - lh - 10), (x + lw + 8, y0), HUD_BG, -1)
    cv2.putText(img, label, (x + 4, y0 - 6), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)
    return img


def draw_init(img, box):
    x, y, w, h = (int(round(v)) for v in box)
    cv2.rectangle(img, (x, y), (x + w, y + h), COLORS[sm.TRACKING], max(2, img.shape[1] // 400), cv2.LINE_AA)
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


def positive_int(s):
    v = int(s)
    if v <= 0:
        raise argparse.ArgumentTypeError(f"must be > 0, got {v}")
    return v


def non_negative_int(s):
    v = int(s)
    if v < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {v}")
    return v


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", default=sm.DEFAULT_VARIANT, choices=sorted(sm.VARIANTS),
                   help="pysot checkpoint: r50_lt (siamrpn_r50_l234_dwxcorr_lt) or r50 (siamrpn_r50_l234_dwxcorr)")
    p.add_argument("--artifact-dir", default=None,
                   help="compiled model (default: compiled_artifacts/siamrpn_pp_<variant>_c1)")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", help="video file")
    src.add_argument("--camera", type=non_negative_int, help="camera index (cv2.VideoCapture)")
    p.add_argument("--init-bbox", default=None, help="x,y,w,h of the target in the first frame")
    p.add_argument("--start-frame", type=non_negative_int, default=0)
    p.add_argument("--n-frames", type=positive_int, default=None, help="stop after this many frames")
    p.add_argument("--out", default=None, help="annotated output video (.mp4)")
    p.add_argument("--csv", default=None, help="per-frame boxes, scores and states (.csv)")
    p.add_argument("--output-fps", type=float, default=None, help="output video fps (default: the source's)")
    p.add_argument("--gif", default=None, help="also write an animated gif here")
    p.add_argument("--gif-width", type=positive_int, default=640)
    p.add_argument("--show", action="store_true", help="display the annotated frames in a window (q quits)")
    p.add_argument("--show-fps", action="store_true", help="draw the tracker's own rate in the overlay")
    t = p.add_argument_group("tracking")
    d = sm.TrackerConfig()
    t.add_argument("--redetect", action="store_true",
                   help="when the score drops below --conf-low, search a 2x2 grid of crops around the "
                        "last position until the score exceeds --conf-high")
    t.add_argument("--conf-low", type=float, default=d.conf_low, help="below: hold the box")
    t.add_argument("--conf-high", type=float, default=d.conf_high, help="with --redetect: target found again")
    t.add_argument("--penalty-k", type=float, default=None, help="scale/aspect change penalty (default: the variant's)")
    t.add_argument("--window-influence", type=float, default=None, help="cosine window weight (default: the variant's)")
    t.add_argument("--lr", type=float, default=None, help="box-size update rate (default: the variant's)")
    args = p.parse_args()
    if args.output_fps is not None and args.output_fps <= 0:
        p.error("--output-fps must be > 0")
    return args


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
        try:
            init_box = [float(v) for v in args.init_bbox.split(",")]
        except ValueError:
            raise SystemExit(f"--init-bbox must be x,y,w,h, got {args.init_bbox!r}")
        if len(init_box) != 4:
            raise SystemExit(f"--init-bbox must be x,y,w,h, got {args.init_bbox!r}")
    elif args.show:
        x, y, w, h = cv2.selectROI("select target, then ENTER", frame, showCrosshair=False)
        cv2.destroyWindow("select target, then ENTER")
        init_box = [float(x), float(y), float(w), float(h)]
    else:
        raise SystemExit("--init-bbox x,y,w,h is required for this source (or use --show to draw it)")
    if init_box[2] <= 0 or init_box[3] <= 0:
        raise SystemExit(f"empty init box {init_box}")

    cfg = sm.TrackerConfig.for_variant(args.variant, redetect=args.redetect, conf_low=args.conf_low,
                                       conf_high=args.conf_high, penalty_k=args.penalty_k,
                                       window_influence=args.window_influence, lr=args.lr)
    m = sm.load_model(args.variant, args.artifact_dir)
    tracker = sm.Tracker(m, cfg)
    label = f"{args.variant} int8, 1 AIPU core" + (", re-detection" if args.redetect else "")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out_fps = args.output_fps or src_fps
    repeat = max(1, round(out_fps / src_fps))  # keep real-time duration when out_fps > src_fps
    writer = gif = csv_file = None
    rates = []
    idx = 0
    try:
        tracker.initialize(frame, init_box)
        for _ in range(2):  # warm-up dispatches, then restart from the init box
            tracker.track(frame)
        tracker.initialize(frame, init_box)
        if args.csv:
            csv_file = open(args.csv, "w", newline="")
            rows = csv.writer(csv_file)
            rows.writerow(["frame", "x", "y", "w", "h", "score", "state"])
            rows.writerow([args.start_frame, *init_box, "", "init"])

        while True:
            if idx > 0:
                ok, frame = cap.read()
                if not ok or (args.n_frames and idx >= args.n_frames):
                    break
                t0 = time.perf_counter()
                res = tracker.track(frame)
                rates.append(1.0 / (time.perf_counter() - t0))
                canvas = draw_result(frame.copy(), res)
                hud = [f"SiamRPN++ {label}"]
                if args.show_fps:
                    hud.append(f"tracker {rates[-1]:5.1f} FPS, avg {np.mean(rates):5.1f}")
                if csv_file:
                    rows.writerow([args.start_frame + idx, *(round(v, 2) for v in res.bbox), round(res.score, 4),
                                   res.state])
            else:
                canvas = draw_init(frame.copy(), init_box)
                hud = [f"SiamRPN++ {label}", "init"]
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
                cv2.imshow("SiamRPN++", canvas)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            idx += 1
    finally:
        m.release()
        cap.release()
        if writer is not None:
            writer.release()
        if csv_file is not None:
            csv_file.close()
        if args.show:
            cv2.destroyAllWindows()
    if gif is not None:
        gif.close()
    if rates:
        r = np.array(rates)
        print(f"{idx} frames, {label}: tracker FPS mean {r.mean():.1f} (min {r.min():.1f}, max {r.max():.1f})")
    for path in (args.out, args.gif, args.csv):
        if path:
            print(f"wrote {Path(path).resolve()}")


if __name__ == "__main__":
    main()
