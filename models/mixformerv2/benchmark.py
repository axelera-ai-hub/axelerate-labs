#!/usr/bin/env python3
"""Produce every number in the README's Performance section.

    python benchmark.py --video clip.mp4 --init-bbox x,y,w,h                   # both variants (needs the Metis card)
    python benchmark.py --video clip.mp4 --init-bbox x,y,w,h --variants base

The tracker runs on a single AIPU core: each search crop is centred on the previous frame's
prediction, so frames are processed one at a time.

Definitions
  device       one `_run_graph` dispatch with inputs already prepared: the time Metis needs,
               plus the PCIe transfer and runtime call overhead
  end-to-end   one tracked frame from a decoded frame in memory: search crop, int8 quantization,
               device dispatch and box decode, measured on --video
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np

import model as mf

HERE = Path(__file__).resolve().parent


def stats_ms(seconds):
    a = np.asarray(seconds) * 1e3
    return {"mean_ms": round(float(a.mean()), 3), "p95_ms": round(float(np.percentile(a, 95)), 3),
            "fps": round(float(1e3 / a.mean()), 2), "n": int(a.size)}


def load_frames(video, n=0):
    cap = cv2.VideoCapture(video)
    frames = []
    while not n or len(frames) < n:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    if not frames:
        raise SystemExit(f"cannot read {video}")
    return frames


def bench_device(backbone, tracker, frames, box0, iters):
    """Time the device dispatch alone, on a real template/search pair."""
    tracker.initialize(frames[0], box0)
    crop, _ = mf.sample_target(frames[1], box0, mf.SEARCH_FACTOR, backbone.config.search_size)
    backbone.run(crop)  # stage the pixels of a real search crop
    named = {"pixels": backbone._pixels, "attn_mask": backbone._mask}
    inputs = [named[n] for n, _, _ in backbone._inputs]
    run = backbone.instance._run_graph
    for _ in range(20):
        run(graph=backbone.graph, inputs=inputs, outputs=[backbone._out])
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        run(graph=backbone.graph, inputs=inputs, outputs=[backbone._out])
        times.append(time.perf_counter() - t0)
    return times


def bench_end_to_end(tracker, frames, box0, passes):
    times = []
    for _ in range(passes):  # re-initialise on frame 0 for every pass over the clip
        tracker.initialize(frames[0], box0)
        for frame in frames[1:]:
            t0 = time.perf_counter()
            tracker.track(frame)
            times.append(time.perf_counter() - t0)
    return times


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variants", nargs="+", default=list(mf.VARIANTS), choices=mf.VARIANTS)
    p.add_argument("--video", required=True, help="video file to track through")
    p.add_argument("--init-bbox", required=True, help="x,y,w,h of the target in the first frame")
    p.add_argument("--passes", type=int, default=3, help="passes over the clip in the end-to-end loop")
    p.add_argument("--device-iters", type=int, default=1000)
    p.add_argument("--json", default=str(HERE / "benchmark_results.json"))
    args = p.parse_args()

    from importlib.metadata import PackageNotFoundError, version

    try:
        rt = version("axelera-rt")
    except PackageNotFoundError:
        rt = None
    results = {"environment": {"host": platform.node(), "cpu": platform.processor() or platform.machine(),
                               "python": platform.python_version(), "axelera_rt": rt},
               "video": str(Path(args.video).resolve().relative_to(HERE)) if Path(args.video).resolve().is_relative_to(HERE)
               else args.video, "perf": {}}
    frames = load_frames(args.video)
    box0 = [float(v) for v in args.init_bbox.split(",")]
    for variant in args.variants:
        bb = mf.load_backbone(variant)
        try:
            tracker = mf.Tracker(bb)
            dev = bench_device(bb, tracker, frames, box0, args.device_iters)
            bench_end_to_end(tracker, frames[:30], box0, 1)  # warm-up
            e2e = bench_end_to_end(tracker, frames, box0, args.passes)
        finally:
            bb.release()
        results["perf"][variant] = {"device": stats_ms(dev), "end_to_end": stats_ms(e2e)}
        print(f"[perf] {variant}: device {stats_ms(dev)}  end-to-end {stats_ms(e2e)}", flush=True)

    path = Path(args.json)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2))
    print()
    print("| Variant | Device FPS | Device latency mean / p95 (ms) | End-to-end FPS | End-to-end latency mean / p95 (ms) |")
    print("|---|---|---|---|---|")
    for v, r in results["perf"].items():
        d, e = r["device"], r["end_to_end"]
        print(f"| {v} | {d['fps']:.1f} | {d['mean_ms']:.2f} / {d['p95_ms']:.2f} | "
              f"{e['fps']:.1f} | {e['mean_ms']:.2f} / {e['p95_ms']:.2f} |")
    print(f"\nresults: {path}")


if __name__ == "__main__":
    main()
