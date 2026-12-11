# MixFormerV2 single-object tracking

<img src="assets/demo.gif" width="100%" alt="MixFormerV2-base following one car along a forest road, int8 on the Axelera Edge 130p">
*MixFormerV2-base, int8 on one AIPU core of an Axelera Edge 130p, following one of two cars along
a winding forest road seen from a drone, produced by `pipeline.py`. The overlay shows the
tracker's own rate per frame.*

## Task

Single-object tracking: you give the tracker a box around an object in the first frame, and it
follows that object through the rest of the video, returning one box per frame. There is no class
list; whatever is inside the first box is the target.

MixFormerV2 ([paper](https://arxiv.org/abs/2305.15896),
[MCG-NJU/MixFormerV2](https://github.com/MCG-NJU/MixFormerV2)) is a one-stream transformer
tracker. A template crop around the initial box and a search crop around the last prediction go
through one ViT together with four regression tokens, and a small head turns those tokens into the
box edges. Two released sizes are supported:

| Variant | Blocks | Template / search crop | Use it for |
|---|---|---|---|
| small | 4 | 112 / 224 px | speed |
| base | 8 | 128 / 288 px | harder scenes |

* **Input**: video frames (BGR) and an initial `[x, y, w, h]` box.
* **Output**: one `[x, y, w, h]` box per frame.
* On Metis: patch embedding, all transformer blocks and most of the box head, in one int8
  dispatch per frame. On the host: cropping, the last box-head layer and box bookkeeping. See
  [IMPLEMENTATION.md](IMPLEMENTATION.md).
* **One AIPU core.** Each frame's search crop is centred on the previous frame's prediction, so
  frame N cannot start before frame N-1 is done. The tracker therefore runs one frame at a time,
  on a single core.

## Install

Needs an Axelera Edge 130p with the `metis-dkms` driver installed (see the Voyager SDK
[install guide](https://github.com/axelera-ai-hub/voyager-sdk/blob/v1.9.0/docs/user-guides/sdk-install.md)).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # axelera-rt 1.9.0, OpenCV, NumPy, Pillow
./scripts/fetch_artifacts.sh
```

`fetch_artifacts.sh` downloads the compiled models into `compiled_artifacts/`. It reads from
`$AXELERATE_URL` (default `https://media.axelera.ai/artifacts/experimental/axelerate/v2`) and needs `curl`. No sample video is included: bring your own clip.

## Quick start

Track an object through your own video: pass the target's box in the first frame as `x,y,w,h`:

```bash
python pipeline.py --variant small --video my_clip.mp4 --init-bbox 420,180,96,210 --out tracked.mp4
```

A camera, drawing the initial box with the mouse (needs a display):

```bash
python pipeline.py --variant small --camera 0 --show
```

`--gif out.gif` writes a gif as well.

From Python:

```python
import model

tracker = model.Tracker(model.load_backbone("small"))
tracker.initialize(first_frame, [x, y, w, h])
for frame in frames:
    x, y, w, h = tracker.track(frame)
```

## Performance

Host: Intel Core i5-12500, 32 GB, Ubuntu 22.04. Card: Axelera Edge 130p, one AIPU core.
Voyager SDK 1.9.0. All numbers are from `benchmark.py` on 1280x720 frames. The model always sees the
same fixed-size crops, so the numbers do not depend on the video.

| Variant | Device FPS | Device latency mean / p95 (ms) | End-to-end FPS | End-to-end latency mean / p95 (ms) |
|---|---|---|---|---|
| small | 106.7 | 9.37 / 9.62 | 99.3 | 10.07 / 10.30 |
| base | 29.8 | 33.61 / 33.84 | 28.8 | 34.76 / 35.05 |

* **Device**: one dispatch of the compiled model (the time on Metis plus the PCIe transfer and
  runtime call), inputs already prepared.
* **End-to-end**: one tracked frame from a decoded 1280x720 frame in memory: search crop, int8
  quantization, dispatch and box decode.

```bash
python benchmark.py --video my_clip.mp4 --init-bbox x,y,w,h    # prints this table, writes benchmark_results.json
```

## How it works

[IMPLEMENTATION.md](IMPLEMENTATION.md) covers the host/device split and the artifact layout.

## License

MixFormerV2 and its checkpoints are released by MCG-NJU under the MIT license, kept here as
[LICENSE](LICENSE).
