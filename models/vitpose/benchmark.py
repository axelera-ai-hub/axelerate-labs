#!/usr/bin/env python3
"""Produce every number in the README's Performance section.

    python benchmark.py --video clip.mp4                  # needs the Metis card

The person boxes are detected once up front (pipeline.py's RT-DETR on the CPU), so the numbers
below are the pose model alone, per person, at batch 1:

  device      one dispatch of the compiled model (12 ViT blocks + final norm), inputs prepared:
              the time on Metis plus the PCIe transfer and runtime call
  model       a prepared crop to heatmaps: host patch embedding, the dispatch, the host head
  per person  a frame and a box to 17 keypoints: the affine crop, the model and the keypoint decode
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np

import model as vp
from pipeline import PersonDetector

HERE = Path(__file__).resolve().parent


def stats_ms(seconds):
    a = np.asarray(seconds) * 1e3
    return {"mean_ms": round(float(a.mean()), 3), "p95_ms": round(float(np.percentile(a, 95)), 3),
            "fps": round(float(1e3 / a.mean()), 2), "n": int(a.size)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", required=True, help="video file with people in it")
    p.add_argument("--frames", type=int, default=60, help="frames to detect people in")
    p.add_argument("--max-people", type=int, default=8)
    p.add_argument("--device-iters", type=int, default=500)
    p.add_argument("--json", default=str(HERE / "benchmark_results.json"))
    args = p.parse_args()

    cap = cv2.VideoCapture(args.video)
    frames = []
    while len(frames) < args.frames:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    detector = PersonDetector()
    work = [(f, b) for f in frames for b in detector(f)[: args.max_people]]
    if not work:
        raise SystemExit(f"no people found in {args.video}")

    m = vp.load_model()
    try:
        m.embed(m.crop(*work[0]))
        for _ in range(20):
            m.dispatch()
        dev = []
        for _ in range(args.device_iters):
            t0 = time.perf_counter()
            m.dispatch()
            dev.append(time.perf_counter() - t0)
        model_t, person_t = [], []
        for f, b in work * 2:
            t0 = time.perf_counter()
            crop = m.crop(f, b)
            t1 = time.perf_counter()
            m.embed(crop)
            m.dispatch()
            hm = m.head()
            t2 = time.perf_counter()
            vp.decode(hm, b, m.input_w, m.input_h)
            t3 = time.perf_counter()
            model_t.append(t2 - t1)
            person_t.append(t3 - t0)
        cores = m.cores
    finally:
        m.release()

    from importlib.metadata import PackageNotFoundError, version

    try:
        rt = version("axelera-rt")
    except PackageNotFoundError:
        rt = None
    results = {"environment": {"cpu": platform.processor() or platform.machine(), "axelera_rt": rt},
               "cores": cores, "people": len(work),
               "device": stats_ms(dev), "model": stats_ms(model_t), "per_person": stats_ms(person_t)}
    Path(args.json).write_text(json.dumps(results, indent=2))
    print(f"\n{len(work)} person crops from {len(frames)} frames, {cores}-core build\n")
    print("| | Latency mean / p95 (ms) | People per second |")
    print("|---|---|---|")
    for key, name in (("device", "Device"), ("model", "Model"), ("per_person", "Per person")):
        r = results[key]
        print(f"| {name} | {r['mean_ms']:.2f} / {r['p95_ms']:.2f} | {r['fps']:.1f} |")
    print(f"\nresults: {args.json}")


if __name__ == "__main__":
    main()
