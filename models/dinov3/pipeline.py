#!/usr/bin/env python3
"""DINOv3 patch features on a video or a camera: every frame through DINOv3 on Metis, written as the
frame beside a colour picture of its patch features.

    python pipeline.py --video clip.mp4 --out clip_features.mp4
    python pipeline.py --camera 0 --show
    python pipeline.py --variant small --size 224 --video clip.mp4 --out clip_features.mp4

The colours are the three main directions (principal components) of the patch features, mapped to
red, green and blue: patches the model sees as similar get similar colours, with no labels or
training. The three directions are fitted on the first `--fit-frames` frames and then kept fixed,
so a colour means the same thing for the rest of the video.

The HUD shows the model rate: the resize, the int8 lookup and patch cut, the dispatch and splitting
the output into tokens. Decoding, the colour mapping and writing the video are not included.
"""

from __future__ import annotations

import argparse
import time

import cv2
import numpy as np

import model as dinov3


class FeatureColours:
    """Patch features (g, g, D) -> an RGB picture (g, g, 3) through a fixed 3-component PCA."""

    def __init__(self, fit_frames: int) -> None:
        self.fit_frames = fit_frames
        self._seen = []
        self.mean = self.axes = self.lo = self.hi = None

    def update(self, feats: np.ndarray) -> None:
        """Refit on the patch features of every frame seen so far, until `fit_frames` frames."""
        if len(self._seen) >= self.fit_frames:
            return
        self._seen.append(feats.reshape(-1, feats.shape[-1]))
        x = np.concatenate(self._seen)
        mean = x.mean(0)
        _, _, vt = np.linalg.svd(x - mean, full_matrices=False)
        axes = vt[:3]
        if self.axes is not None:  # keep each axis pointing the same way, so colours do not flip
            axes *= np.sign(np.sum(axes * self.axes, axis=1, keepdims=True) + 1e-12)
        proj = (x - mean) @ axes.T
        self.mean, self.axes = mean, axes
        self.lo, self.hi = np.percentile(proj, 1, axis=0), np.percentile(proj, 99, axis=0)

    def __call__(self, feats: np.ndarray) -> np.ndarray:
        g = feats.shape[0]
        proj = (feats.reshape(-1, feats.shape[-1]) - self.mean) @ self.axes.T
        rgb = np.clip((proj - self.lo) / (self.hi - self.lo + 1e-9), 0.0, 1.0)
        return (rgb.reshape(g, g, 3) * 255).astype(np.uint8)


def draw_hud(img, lines):
    """White text on a black box, readable on any background."""
    width = max(cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0][0] for s in lines)
    cv2.rectangle(img, (6, 6), (18 + width, 12 + 24 * len(lines)), (0, 0, 0), -1)
    for i, s in enumerate(lines):
        cv2.putText(img, s, (12, 28 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)


def side_by_side(frame_bgr: np.ndarray, colours_rgb: np.ndarray, half_w: int) -> np.ndarray:
    """The frame and its feature colours, each scaled to `half_w` wide at the frame's aspect ratio
    (the model sees the frame stretched to a square; the picture is stretched back)."""
    h, w = frame_bgr.shape[:2]
    half_h = round(half_w * h / w)
    left = cv2.resize(frame_bgr, (half_w, half_h), interpolation=cv2.INTER_AREA)
    right = cv2.resize(cv2.cvtColor(colours_rgb, cv2.COLOR_RGB2BGR), (half_w, half_h), interpolation=cv2.INTER_LINEAR)
    return np.concatenate([left, right], axis=1)


def _positive_int(text: str) -> int:
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, not {n}")
    return n


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", choices=sorted(dinov3.VARIANTS), default=dinov3.DEFAULT_VARIANT,
                   help="base = ViT-B/16 (default), small = ViT-S/16")
    p.add_argument("--size", type=int, choices=dinov3.SIZES, default=dinov3.DEFAULT_SIZE,
                   help="model input, square (default 512 = 32x32 patches; 224 = 14x14)")
    p.add_argument("--artifact-dir", default=None, help="compiled model (default: compiled_artifacts/<build>)")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", help="video file")
    src.add_argument("--camera", type=int, help="camera index (cv2.VideoCapture)")
    p.add_argument("--fit-frames", type=_positive_int, default=10, help="frames the colour mapping is fitted on (default 10, at least 1)")
    p.add_argument("--width", type=_positive_int, default=640, help="width of each half of the output (default 640)")
    p.add_argument("--n-frames", type=_positive_int, default=None, help="stop after this many frames")
    p.add_argument("--out", default=None, help="annotated output video (.mp4)")
    p.add_argument("--show", action="store_true", help="display the annotated frames in a window (q quits)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cap = cv2.VideoCapture(args.video if args.video else args.camera)
    if not cap.isOpened():
        raise SystemExit(f"could not open {args.video or f'camera {args.camera}'}")
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    m = dinov3.load_model(args.variant, args.size, artifact_dir=args.artifact_dir)
    label = f"{m.name} int8 Metis, {m.cores} cores, {args.size}x{args.size}"
    colours = FeatureColours(args.fit_frames)
    writer = None
    times = []
    try:
        n = 0
        while args.n_frames is None or n < args.n_frames:
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.perf_counter()
            feats = m.embed(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))["patch_tokens"]
            if n > 0:  # the first call also warms up the runtime
                times.append(time.perf_counter() - t0)
            colours.update(feats)
            out = side_by_side(frame, colours(feats), args.width)
            draw_hud(out, [label, f"{1.0 / np.mean(times) if times else 0.0:.1f} FPS"])
            if args.out:
                if writer is None:
                    h, w = out.shape[:2]
                    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))
                writer.write(out)
            if args.show:
                cv2.imshow("DINOv3", out)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            n += 1
    finally:
        m.release()
        cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()
    if times:
        print(f"{n} frames: model {np.mean(times) * 1e3:.1f} ms per frame, {1.0 / np.mean(times):.1f} FPS")
    if args.out:
        print(f"wrote {args.out}" if writer is not None else f"no frames read: {args.out} not written")


if __name__ == "__main__":
    main()
