#!/usr/bin/env python3
"""Produce every number in the README's Performance section.

    python benchmark.py --video clip.mp4 --all                       # every build: the README table
    python benchmark.py --video clip.mp4 --variant small --size 224  # one build (fastest cores)
    python benchmark.py --video clip.mp4 --variant base --cores 1    # the 1-core build

The frames are decoded into memory up front, so the numbers below are the model alone, at batch 1:

  Metis       ("device" in the JSON) one dispatch of the compiled model (the whole network),
              inputs prepared: the time on Metis plus the PCIe transfer and runtime call
  end-to-end  ("per_frame" in the JSON) a decoded frame to its features: the resize to a square,
              the int8 lookup and patch cut, the dispatch and splitting the output into tokens

One image is in flight at a time (a multi-core build shards each image over its cores), so
FPS = 1000 / mean latency.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np

import model as dinov3

HERE = Path(__file__).resolve().parent


def stats_ms(seconds):
    a = np.asarray(seconds) * 1e3
    return {"mean_ms": round(float(a.mean()), 3), "p95_ms": round(float(np.percentile(a, 95)), 3),
            "fps": round(float(1e3 / a.mean()), 2), "n": int(a.size)}


def _positive_int(text: str) -> int:
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, not {n}")
    return n


def run_one(frames, variant, size, cores, device_iters):
    m = dinov3.load_model(variant, size, cores)
    try:
        m.quantize(m.preprocess(frames[0]))
        for _ in range(10):
            m.dispatch()
        dev = []
        for _ in range(device_iters):
            t0 = time.perf_counter()
            m.dispatch()
            dev.append(time.perf_counter() - t0)
        frame_t = []
        for f in frames:
            t0 = time.perf_counter()
            m.embed(f)
            frame_t.append(time.perf_counter() - t0)
        return {"model": m.name, "variant": variant, "size": size, "cores": m.cores,
                "device": stats_ms(dev), "per_frame": stats_ms(frame_t)}
    finally:
        m.release()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", required=True, help="video file")
    p.add_argument("--variant", choices=sorted(dinov3.VARIANTS), default=dinov3.DEFAULT_VARIANT)
    p.add_argument("--size", type=int, choices=dinov3.SIZES, default=dinov3.DEFAULT_SIZE)
    p.add_argument("--cores", type=int, default=None, help="1 for the 1-core build (default: the fastest build)")
    p.add_argument("--all", action="store_true", help="every variant, size and build (the README table)")
    p.add_argument("--frames", type=_positive_int, default=100, help="frames to decode and run (default 100)")
    p.add_argument("--device-iters", type=_positive_int, default=200,
                   help="timed dispatches of one prepared frame, after 10 warm-ups (default 200)")
    p.add_argument("--json", default=str(HERE / "benchmark_results.json"))
    args = p.parse_args()

    cap = cv2.VideoCapture(args.video)
    frames = []
    while len(frames) < args.frames:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise SystemExit(f"could not read frames from {args.video}")

    if args.all:
        builds = [(v, s, c) for v in ("small", "base") for s in dinov3.SIZES for c in (dinov3.DEFAULT_CORES[(v, s)], 1)]
    else:
        builds = [(args.variant, args.size, args.cores)]
    rows = []
    for i, (v, s, c) in enumerate(builds):
        if i:
            time.sleep(10)  # let the runtime free the previous build's cores before the next connect
        rows.append(run_one(frames, v, s, c, args.device_iters))

    from importlib.metadata import PackageNotFoundError, version

    try:
        rt = version("axelera-rt")
    except PackageNotFoundError:
        rt = None
    h, w = frames[0].shape[:2]
    results = {"environment": {"cpu": platform.processor() or platform.machine(), "axelera_rt": rt},
               "frames": len(frames), "frame_size": [w, h], "builds": rows}
    Path(args.json).write_text(json.dumps(results, indent=2))
    print(f"\n{len(frames)} frames of {w}x{h}\n")
    print("| Model | Input | AIPU cores | Metis latency (ms) | Metis FPS | End-to-end latency (ms) | End-to-end FPS |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        d, f = r["device"], r["per_frame"]
        print(f"| {r['model']} | {r['size']}x{r['size']} | {r['cores']} | {d['mean_ms']:.2f} | {d['fps']:.1f} "
              f"| {f['mean_ms']:.2f} | {f['fps']:.1f} |")
    print(f"\nresults: {args.json}")


if __name__ == "__main__":
    main()
