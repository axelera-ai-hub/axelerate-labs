#!/usr/bin/env python3
"""Produce every number in the README's Performance section.

    python benchmark.py --video clip.mp4 --crop 0,420,1280,200          # needs the card
    python benchmark.py --video clip.mp4 --label final                  # also writes results/final.txt with a conditions header

  model fps  the slowest compiled model's one-core device fps times the cores the pipeline gives it:
           the rate on the card, host steps excluded (a strong enough host reaches it)
  compute  the time each compiled model spends on one AIPU core, from the card's own tracer
           (axrunmodel, which installs with axelera-rt, 1 core, --compute-seconds each); no PCIe, runtime
           call or host work; "all three" is the sum for one frame
  device   one dispatch of each compiled model on one AIPU core from Python, input prepared: the compute
           above plus the PCIe transfer and runtime call; "all three" dispatches the three in a row
  model    the 800x320 road image to the lane proposals: the three compiled models and the host
           steps between them; no crop, resize, lane NMS or drawing
  e2e      a decoded frame to the drawn frame: crop and resize, the model, lane NMS and decode, drawing

The model and e2e rows run twice: one frame at a time (latency), and with --in-flight frames in the
pipeline at once over the 4 AIPU cores (throughput, frames / wall time), as pipeline.py runs. Frames
are decoded into memory first, so video decoding is not timed.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import platform
import re
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

import model as mdl

HERE = Path(__file__).resolve().parent


def stats_ms(seconds, wall=None) -> dict:
    """Latency stats in ms; fps = 1000 / mean for one-at-a-time loops, frames / wall when pipelined."""
    a = np.asarray(seconds) * 1e3
    fps = a.size / wall if wall else 1e3 / a.mean()
    return {
        "mean_ms": round(float(a.mean()), 3),
        "p50_ms": round(float(np.percentile(a, 50)), 3),
        "p95_ms": round(float(np.percentile(a, 95)), 3),
        "p99_ms": round(float(np.percentile(a, 99)), 3),
        "fps": round(float(fps), 2),
        "n": int(a.size),
    }


def read_frames(path: str, n: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(path)
    frames = []
    while len(frames) < n:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames:
        raise SystemExit(f"no frames read from {path}")
    return frames


def conditions(args) -> dict:
    """Header fields describing the run: host, card, driver, firmware and SDK."""
    def sh(cmd):
        try:
            return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
        except Exception:
            return ""
    axv = sh("axdevice -v")
    fw = " ".join(sorted(set(re.findall(r"(?:flver|device_runtime_firmware|bcver|clock)=[^\s,]+", axv))))
    bdf = sh("lspci -D | grep -i -E 'axelera|1f9d' | head -1 | cut -d' ' -f1")
    link = sh(f"cat /sys/bus/pci/devices/{bdf}/current_link_speed /sys/bus/pci/devices/{bdf}/current_link_width") if bdf else ""
    cpu = sh("lscpu | sed -n 's/^Model name:[[:space:]]*//p'")
    return {
        "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host CPU": cpu + f" ({os.cpu_count()} threads)",
        "card": next((ln for ln in axv.splitlines() if ln.startswith("Device")), "axdevice not available"),
        "firmware": fw,
        "PCIe link": " x".join(link.splitlines()),
        "SDK packages": sh("python -m pip list 2>/dev/null | grep -iE '^(axelera-rt|axelera-runtime|axelera-runtime2|torch|torchvision|opencv-python|numpy) '"
                           " | awk '{printf \"%s==%s \", $1, $2}'"),
        "settings": f"{mdl.ACCELERATOR}: backbone on {args.backbone_cores} cores, heads and ROI head on 1 core each; "
                    f"{args.anchors} anchors; input 800x320; crop {args.crop}; in flight {args.in_flight}; "
                    f"{args.workers} host workers",
        "media / run length": f"{Path(args.video).name}, {args.frames} frames decoded into memory, "
                              f"device {args.device_iters} iterations, compute {args.compute_seconds} s per model",
        "idle host": args.idle,
        "Europa debug log": "n/a",
        "python": platform.python_version(),
    }


def compute_rows(artifact_dir: Path, anchors: int, seconds: int) -> dict:
    """Time on one AIPU core per compiled model: axrunmodel's device fps (the card's tracer), as ms."""
    m3 = "m3_roi.axm" if anchors == 500 else f"m3_roi_a{anchors}.axm"
    rows, total = {}, 0.0
    for key, name in (("compute_backbone", "m1_backbone.axm"), ("compute_heads", "m2_heads.axm"),
                      ("compute_roi", m3)):
        out = subprocess.run(["axrunmodel", str(artifact_dir / name), "--aipu-cores", "1",
                              "--seconds", str(seconds)], capture_output=True, text=True, check=True).stdout
        m = re.search(r"\bdev:([0-9.]+)", out)
        if not m:
            raise SystemExit(f"axrunmodel printed no device fps for {name}:\n{out}")
        fps = float(m.group(1))
        rows[key] = {"ms": round(1e3 / fps, 3), "fps": fps, "seconds": seconds}
        total += 1e3 / fps
    rows["compute"] = {"ms": round(total, 3), "fps": round(1e3 / total, 1), "seconds": seconds}
    return rows


GRAPH_NAMES = {"compute_backbone": "backbone", "compute_heads": "heads", "compute_roi": "ROI head"}


def model_fps(rows: dict, backbone_cores: int) -> dict:
    """The model's rate on the card: the slowest compiled model, at its one-core device fps times the
    cores the pipeline gives it (backbone_cores for the backbone, 1 for the heads and the ROI head).
    The host steps between the models are not included: with a strong enough host the pipeline can
    run at this rate. With backbone_cores=0 the scheduler shares every core between the three models,
    so no graph has its own cores and the model FPS is not defined (fps None, printed as n/a)."""
    if backbone_cores < 1:
        return {"fps": None, "graph": None, "one_core_fps": None, "cores": 0}
    cores = {"compute_backbone": backbone_cores, "compute_heads": 1, "compute_roi": 1}
    key = min(cores, key=lambda k: rows[k]["fps"] * cores[k])
    return {"fps": round(rows[key]["fps"] * cores[key], 1), "graph": GRAPH_NAMES[key],
            "one_core_fps": rows[key]["fps"], "cores": cores[key]}


def headline_table(rows: dict, anchors: int, in_flight: int) -> list[str]:
    """The README Performance table. Pipeline columns are indicative (pipeline.py is a demonstration)."""
    m, c, ef = rows["model_fps"], rows["compute"], rows["e2e_in_flight"]
    mfps = (f"{m['fps']:.1f} ({m['graph']}: {m['one_core_fps']:.1f} x {m['cores']})" if m["fps"] is not None
            else "n/a (cores shared, --backbone-cores 0)")
    return [
        f"| Anchors | Model FPS (slowest graph x its cores) | Device compute, one frame (ms) "
        f"| Pipeline FPS, {in_flight} in flight* | Pipeline latency under load (ms)* |",
        "|---|---|---|---|---|",
        f"| {anchors} | {mfps} | {c['ms']:.2f} "
        f"| {ef['fps']:.1f} | {ef['p50_ms']:.2f} |",
    ]


def device_rows(artifact_dir: Path, anchors: int, iters: int) -> dict:
    """One dispatch of each compiled model on one AIPU core, int8 input buffers prepared once."""
    from axelera.runtime import Context

    m3 = "m3_roi.axm" if anchors == 500 else f"m3_roi_a{anchors}.axm"
    ctx = Context()
    try:
        dev = ctx.list_devices()[0]
        runs = []
        for name in ("m1_backbone.axm", "m2_heads.axm", m3):
            model = ctx.load_model(str(artifact_dir / name))
            inst = ctx.device_connect(device=dev, num_sub_devices=1).load_model_instance(model)
            ins = [np.full(t.shape, t.zero_point, t.dtype) for t in model.inputs()]
            outs = [np.zeros(t.shape, t.dtype) for t in model.outputs()]
            runs.append(lambda inst=inst, ins=ins, outs=outs: inst.run(ins, outs))
        rows = {}
        for key, fns in (("device_backbone", runs[:1]), ("device_heads", runs[1:2]), ("device_roi", runs[2:]),
                         ("device", runs)):
            for _ in range(20):  # warm-up
                for f in fns:
                    f()
            ts = []
            for _ in range(iters):
                t0 = time.perf_counter()
                for f in fns:
                    f()
                ts.append(time.perf_counter() - t0)
            rows[key] = stats_ms(ts)
        return rows
    finally:
        ctx.release()


def pipeline_rows(det, items, in_flight: int, draw: bool) -> tuple[dict, dict]:
    """(one at a time, `in_flight` at once) through det's pipeline. With draw, each result is drawn
    on a copy of its frame inside the timed loop."""
    def run(depth):
        t_in, lats = collections.deque(), []

        def feed():
            for x in items:
                t_in.append(time.perf_counter())
                yield x

        for _ in det.stream(iter(items[:32]), in_flight=depth):  # warm-up
            pass
        t0 = time.perf_counter()
        for frame, out in det.stream(feed(), in_flight=depth):
            if draw:
                mdl.draw_lanes(frame.copy(), out)
            lats.append(time.perf_counter() - t_in.popleft())
        return stats_ms(lats, wall=time.perf_counter() - t0 if depth > 1 else None)

    return run(1), run(in_flight)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", required=True, help="input video")
    p.add_argument("--crop", default=",".join(map(str, mdl.DEFAULT_CROP)), help="road region x,y,w,h")
    p.add_argument("--frames", type=int, default=600, help="frames to decode into memory and time")
    p.add_argument("--device-iters", type=int, default=500)
    p.add_argument("--compute-seconds", type=int, default=5, help="axrunmodel run per compiled model")
    p.add_argument("--in-flight", type=int, default=mdl.IN_FLIGHT, help="frames in flight for the pipelined rows")
    p.add_argument("--workers", type=int, default=mdl.WORKERS, help="host worker threads")
    p.add_argument("--backbone-cores", type=int, default=mdl.BACKBONE_CORES)
    p.add_argument("--anchors", type=int, default=100, choices=mdl.ANCHORS)
    p.add_argument("--artifact-dir", default=None, help="compiled model (default: model.py's)")
    p.add_argument("--json", default=str(HERE / "benchmark_results.json"))
    p.add_argument("--label", default=None, help="also write results/<label>.txt: the table with a conditions header")
    p.add_argument("--idle", choices=["yes", "no"], default="yes", help="was the host idle (header)")
    args = p.parse_args()

    crop = mdl.check_crop(args.crop.split(","))
    art = Path(args.artifact_dir or mdl.DEFAULT_ARTIFACT)
    frames = read_frames(args.video, args.frames)
    x, y, w, h = crop
    roads = [cv2.resize(f[y : y + h, x : x + w], (mdl.IMG_W, mdl.IMG_H), interpolation=cv2.INTER_LINEAR)
             for f in frames]

    rows = compute_rows(art, args.anchors, args.compute_seconds)  # axrunmodel first: it opens the card itself
    rows.update(device_rows(art, args.anchors, args.device_iters))
    kw = dict(artifact_dir=art, crop=crop, anchors=args.anchors, backbone_cores=args.backbone_cores,
              workers=args.workers)
    det = mdl.LaneDetector(pre=False, decode=False, **kw)
    try:
        rows["model"], rows["model_in_flight"] = pipeline_rows(det, roads, args.in_flight, draw=False)
    finally:
        det.release()
    det = mdl.LaneDetector(**kw)
    try:
        rows["e2e"], rows["e2e_in_flight"] = pipeline_rows(det, frames, args.in_flight, draw=True)
    finally:
        det.release()

    rows["model_fps"] = model_fps(rows, args.backbone_cores)  # before the JSON: it holds the README headline
    result = {"conditions": conditions(args), "results": rows}
    Path(args.json).write_text(json.dumps(result, indent=2))

    headline = headline_table(rows, args.anchors, args.in_flight)
    names = {
        "compute_backbone": "Compute: backbone, 1 core", "compute_heads": "Compute: heads, 1 core",
        "compute_roi": "Compute: ROI head, 1 core", "compute": "Compute: all three",
        "device_backbone": "Device call: backbone, 1 core", "device_heads": "Device call: heads, 1 core",
        "device_roi": "Device call: ROI head, 1 core", "device": "Device call: all three, in a row",
        "model": "Model, one frame at a time", "model_in_flight": f"Model, {args.in_flight} frames in flight",
        "e2e": "End to end, one frame at a time", "e2e_in_flight": f"End to end, {args.in_flight} frames in flight",
    }
    lines = headline + ["", "Detail (fps: 1000 / latency for one frame at a time, frames / wall time in flight):", "",
                        "| | Latency mean / p95 (ms) | p50 / p99 (ms) | Frames per second | n |", "|---|---|---|---|---|"]
    for k, r in rows.items():
        if k == "model_fps":
            continue
        if k.startswith("compute"):
            lines.append(f"| {names[k]} | {r['ms']:.2f} | | {r['fps']:.1f} | {r['seconds']} s |")
        else:
            lines.append(f"| {names[k]} | {r['mean_ms']:.2f} / {r['p95_ms']:.2f} | {r['p50_ms']:.2f} / {r['p99_ms']:.2f} "
                         f"| {r['fps']:.1f} | {r['n']} |")
    lines += ["", "* Indicative: pipeline.py is provided for demonstration purposes and is not optimized."]
    table = "\n".join(lines)
    print(table)
    print(f"wrote {args.json}")

    if args.label:
        out = HERE / "results" / f"{args.label}.txt"
        out.parent.mkdir(exist_ok=True)
        header = "\n".join(f"# {k}: {v}" for k, v in result["conditions"].items())
        cmd = "python benchmark.py " + " ".join(
            f"--{k.replace('_', '-')} {Path(v).name if k in ('video', 'artifact_dir') else v}"
            for k, v in vars(args).items() if v is not None and k not in ("json", "label"))
        out.write_text(f"# command: {cmd}\n{header}\n#\n{table}\n")
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
