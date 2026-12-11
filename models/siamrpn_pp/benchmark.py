#!/usr/bin/env python3
"""Produce every number in the README's Performance section.

    python benchmark.py --video clip.mp4 --init-bbox x,y,w,h      # needs the Metis card

The tracker runs on a single AIPU core: each search crop is centred on the previous frame's
result, so frames are processed one at a time.

Definitions
  device       one frame on Metis with the inputs already staged: the search encoder dispatch and
               the cross-correlation head dispatch, including PCIe transfers and runtime calls
  end-to-end   one tracked frame from a decoded frame in memory: search crop, int8 quantization,
               the two dispatches and box decode, measured on --video
  template     initialize(): template crop, the template encoder dispatch and switching the core
               between the template encoder and the search encoder + head (once per target)
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np

import model as sm

HERE = Path(__file__).resolve().parent


def stats_ms(seconds):
    a = np.asarray(seconds) * 1e3
    return {"mean_ms": round(float(a.mean()), 3), "p95_ms": round(float(np.percentile(a, 95)), 3),
            "fps": round(float(1e3 / a.mean()), 2), "n": int(a.size)}


def positive_int(s):
    v = int(s)
    if v <= 0:
        raise argparse.ArgumentTypeError(f"must be > 0, got {v}")
    return v


def load_frames(video, n=0):
    cap = cv2.VideoCapture(video)
    frames = []
    while not n or len(frames) < n:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    if len(frames) < 2:
        raise SystemExit(f"cannot read at least two frames from {video}")
    return frames


def bench_device(model, tracker, frames, box0, iters):
    """Time the device dispatches alone, on a real template/search pair."""
    tracker.initialize(frames[0], box0)
    tracker.track(frames[1])  # stage the pixels of a real search crop
    for _ in range(20):
        model.dispatch()
    enc, head, both = [], [], []
    for _ in range(iters):
        t0 = time.perf_counter()
        model.search.run()
        t1 = time.perf_counter()
        model.head.run(model.head_in, model.head_out)
        t2 = time.perf_counter()
        enc.append(t1 - t0)
        head.append(t2 - t1)
        both.append(t2 - t0)
    return both, enc, head


def bench_template(tracker, frames, box0, n):
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        tracker.initialize(frames[0], box0)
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
    p.add_argument("--video", required=True, help="video file to track through")
    p.add_argument("--init-bbox", required=True, help="x,y,w,h of the target in the first frame")
    p.add_argument("--variant", nargs="+", default=list(sm.VARIANTS), choices=sorted(sm.VARIANTS),
                   help="pysot checkpoints to measure (default: both)")
    p.add_argument("--passes", type=positive_int, default=3, help="passes over the clip in the end-to-end loop")
    p.add_argument("--device-iters", type=positive_int, default=1000)
    p.add_argument("--template-iters", type=positive_int, default=20)
    p.add_argument("--json", default=str(HERE / "benchmark_results.json"))
    args = p.parse_args()

    from importlib.metadata import PackageNotFoundError, version

    try:
        rt = version("axelera-rt")
    except PackageNotFoundError:
        rt = None
    video = Path(args.video).resolve()
    results = {"environment": {"host": platform.node(), "cpu": platform.processor() or platform.machine(),
                               "python": platform.python_version(), "axelera_rt": rt},
               "video": str(video.relative_to(HERE)) if video.is_relative_to(HERE) else args.video, "perf": {}}
    frames = load_frames(args.video)
    try:
        box0 = [float(v) for v in args.init_bbox.split(",")]
    except ValueError:
        raise SystemExit(f"--init-bbox must be x,y,w,h, got {args.init_bbox!r}")
    if len(box0) != 4 or box0[2] <= 0 or box0[3] <= 0:
        raise SystemExit(f"--init-bbox must be x,y,w,h with w, h > 0, got {args.init_bbox!r}")
    for variant in args.variant:
        m = sm.load_model(variant)
        try:
            tracker = sm.Tracker(m)
            dev, enc, head = bench_device(m, tracker, frames, box0, args.device_iters)
            tmpl = bench_template(tracker, frames, box0, args.template_iters)
            bench_end_to_end(tracker, frames[:30], box0, 1)  # warm-up
            e2e = bench_end_to_end(tracker, frames, box0, args.passes)
        finally:
            m.release()
        r = {"device": stats_ms(dev), "search_encoder": stats_ms(enc), "xcorr_head": stats_ms(head),
             "end_to_end": stats_ms(e2e), "template": stats_ms(tmpl)}
        results["perf"][variant] = r
        print(f"[perf] {variant}: {r}", flush=True)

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
    print()
    print("| Variant | Search encoder mean / p95 (ms) | Cross-correlation head mean / p95 (ms) | initialize() mean (ms) |")
    print("|---|---|---|---|")
    for v, r in results["perf"].items():
        a, h, t = r["search_encoder"], r["xcorr_head"], r["template"]
        print(f"| {v} | {a['mean_ms']:.2f} / {a['p95_ms']:.2f} | {h['mean_ms']:.2f} / {h['p95_ms']:.2f} | {t['mean_ms']:.0f} |")
    print(f"\nresults: {path}")


if __name__ == "__main__":
    main()
