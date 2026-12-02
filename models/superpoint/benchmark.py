#!/usr/bin/env python3
"""Produce every number in the README's Performance section.

    python benchmark.py --input clip.mp4              # needs an Axelera Edge 130p

The frames are decoded into memory first, so video decoding is not timed.

  device, 1 core       one dispatch of the SuperPoint encoder on one AIPU core, input prepared
  device, N cores      N instances (one per core) dispatching at the same time, inputs prepared;
                       latency is per dispatch, FPS is the total
  detect, 1 core       a frame to keypoints and descriptors: resize, grayscale, int8 quantize,
                       dispatch, then the host decode (softmax, heatmap, NMS, threshold, border,
                       descriptor sampling)
  detect, N cores      the same with `detect_stream` on N instances, as pipeline.py runs it
  track                one tracker update (descriptor matching against the previous frame, ratio
                       test, step cap and RANSAC outlier rejection) plus
                       collecting the tracks to draw
  detect + track       detect on N cores and track in frame order, as pipeline.py runs it without
                       drawing and writing the output

Each device dispatch includes the PCIe transfers and the runtime call.
"""

from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):  # see pipeline.py
    os.environ.setdefault(_var, "1")

import argparse
import json
import platform
from pathlib import Path
import threading
import time

import cv2
import numpy as np

import model as superpoint
from pipeline import KeypointTracks

HERE = Path(__file__).resolve().parent


def stats_ms(seconds, fps=None) -> dict:
    a = np.asarray(seconds) * 1e3
    return {"mean_ms": round(float(a.mean()), 3), "p95_ms": round(float(np.percentile(a, 95)), 3),
            "fps": round(float(fps if fps is not None else 1e3 / a.mean()), 1), "n": int(a.size)}


def device_parallel(sp: superpoint.SuperPoint, gray: np.ndarray, iters: int):
    """All instances dispatching in a loop at once: per-dispatch latencies and total FPS."""
    n = sp.num_instances
    for k in range(n):
        sp.preprocess(gray, k)
    lat = [[] for _ in range(n)]
    barrier = threading.Barrier(n + 1)

    def worker(k):
        for _ in range(10):
            sp.run(k)
        barrier.wait()
        for _ in range(iters):
            t0 = time.perf_counter()
            sp.run(k)
            lat[k].append(time.perf_counter() - t0)

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(n)]
    for t in threads:
        t.start()
    barrier.wait()
    t0 = time.perf_counter()
    for t in threads:
        t.join()
    elapsed = time.perf_counter() - t0
    return sum(lat, []), n * iters / elapsed


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="video file")
    p.add_argument("--frames", type=int, default=300, help="frames to decode into memory (default: 300)")
    p.add_argument("--num-cores", type=int, default=superpoint.MAX_INSTANCES,
                   help="AIPU cores for the multi-core rows (2-4, default: 4)")
    p.add_argument("--device-iters", type=int, default=300, help="dispatches per device measurement (default: 300)")
    p.add_argument("--json", default=str(HERE / "benchmark_results.json"), help="results file")
    args = p.parse_args()
    if not Path(args.input).is_file():
        p.error(f"--input {args.input} is not a file")
    if args.frames < 2:
        p.error("--frames must be >= 2")
    if not 2 <= args.num_cores <= superpoint.MAX_INSTANCES:
        p.error(f"--num-cores must be 2..{superpoint.MAX_INSTANCES}")
    if args.device_iters < 1:
        p.error("--device-iters must be >= 1")

    n = args.num_cores
    with superpoint.load_model(num_instances=n) as sp:
        cap = cv2.VideoCapture(args.input)
        src_size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        frames = []
        while len(frames) < args.frames:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        cap.release()
        if len(frames) < 2:
            raise SystemExit(f"need at least 2 frames in {args.input}")

        # Device: one dispatch on one core, then all instances at once.
        gray = sp.to_gray(frames[0])
        sp.preprocess(gray, 0)
        for _ in range(10):
            sp.run(0)
        dev1 = []
        for _ in range(args.device_iters):
            t0 = time.perf_counter()
            sp.run(0)
            dev1.append(time.perf_counter() - t0)
        devn, devn_fps = device_parallel(sp, gray, args.device_iters)

        # Detect on one instance, frame by frame.
        for f in frames[:10]:
            sp.detect(f)
        det1, feats = [], []
        for f in frames:
            t0 = time.perf_counter()
            feats.append(sp.detect(f))
            det1.append(time.perf_counter() - t0)

        # Detect on all instances.
        list(sp.detect_stream(frames[:20]))
        t0 = time.perf_counter()
        detn = [feat.detect_ms / 1e3 for feat in sp.detect_stream(frames)]
        detn_fps = len(frames) / (time.perf_counter() - t0)

        # Tracking step alone, on the features detected above.
        tracker = KeypointTracks()
        track = []
        for feat in feats:
            t0 = time.perf_counter()
            tracker.update(feat.keypoints, feat.descriptors)
            tracker.current(2)
            track.append(time.perf_counter() - t0)

        # Detect on all instances + track in order.
        tracker = KeypointTracks()
        t0 = time.perf_counter()
        both = []
        for feat in sp.detect_stream(frames):
            t1 = time.perf_counter()
            tracker.update(feat.keypoints, feat.descriptors)
            tracker.current(2)
            both.append(feat.detect_ms / 1e3 + time.perf_counter() - t1)
        both_fps = len(frames) / (time.perf_counter() - t0)

    from importlib.metadata import PackageNotFoundError, version

    try:
        rt = version("axelera-rt")
    except PackageNotFoundError:
        rt = None
    results = {
        "environment": {"cpu": platform.processor() or platform.machine(), "axelera_rt": rt},
        "frames": len(frames), "source_size": list(src_size), "model_size": list(sp.size),
        "keypoints_median": float(np.median([len(f) for f in feats])),
        "device_1core": stats_ms(dev1),
        "device_ncores": {"cores": n, **stats_ms(devn, fps=devn_fps)},
        "detect_1core": stats_ms(det1),
        "detect_ncores": {"cores": n, **stats_ms(detn, fps=detn_fps)},
        "track": stats_ms(track),
        "detect_track_ncores": {"cores": n, **stats_ms(both, fps=both_fps)},
    }
    Path(args.json).write_text(json.dumps(results, indent=2))
    print(f"\n{len(frames)} frames, {src_size[0]}x{src_size[1]} resized to {sp.size[0]}x{sp.size[1]}, "
          f"median {results['keypoints_median']:.0f} keypoints\n")
    print("| | Latency mean / p95 (ms) | Frames per second |")
    print("|---|---|---|")
    for key, name in (("device_1core", "Device, 1 core"), ("device_ncores", f"Device, {n} cores"),
                      ("detect_1core", "Detect, 1 core"), ("detect_ncores", f"Detect, {n} cores"),
                      ("track", "Track (host)"), ("detect_track_ncores", f"Detect + track, {n} cores")):
        r = results[key]
        print(f"| {name} | {r['mean_ms']:.2f} / {r['p95_ms']:.2f} | {r['fps']:.1f} |")
    print(f"\nresults: {args.json}")


if __name__ == "__main__":
    main()
