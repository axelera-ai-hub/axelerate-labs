# OSTrack single-object tracking

<img src="assets/demo.gif" width="100%" alt="OSTrack following one antelope seen from a drone, int8 on the Axelera Edge 130p">
*OSTrack-256, int8 on one AIPU core of an Axelera Edge 130p, following one of two running
antelope in a drone shot, produced by `pipeline.py`. The overlay shows the tracker's own rate per
frame.*

## Task

Single-object tracking: you give the tracker a box around an object in the first frame, and it
follows that object through the rest of the video, returning one box per frame. There is no class
list; whatever is inside the first box is the target.

OSTrack ([paper](https://arxiv.org/abs/2203.11991), [botaoye/OSTrack](https://github.com/botaoye/OSTrack))
is a one-stream transformer tracker. A 128 px template crop around the initial box and a 256 px
search crop around the last prediction are cut into 16x16 patches and processed together by one
ViT-B/16. A CENTER head on the search tokens predicts a centre heat map, a box size and an offset,
and the peak of the heat map gives the box.

* **Input**: video frames (BGR) and an initial `[x, y, w, h]` box.
* **Output**: one `[x, y, w, h]` box per frame.
* On Metis: patch embedding, all 12 transformer blocks and the CENTER head, in one int8 dispatch
  per frame. On the host: cropping, picking the peak of the heat map and box bookkeeping. See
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

`fetch_artifacts.sh` downloads the compiled model into `compiled_artifacts/`. It reads from
`$AXELERATE_URL` (default `https://media.axelera.ai/artifacts/experimental/axelerate/v2`) and needs `curl`. No sample video is included: bring your own clip.

## Quick start

Track an object through your own video: pass the target's box in the first frame as `x,y,w,h`:

```bash
python pipeline.py --video my_clip.mp4 --init-bbox 420,180,96,210 --out tracked.mp4
```

A camera, drawing the initial box with the mouse (needs a display):

```bash
python pipeline.py --camera 0 --show
```

`--gif out.gif` writes a gif as well.

From Python:

```python
import model

tracker = model.Tracker(model.load_model())
tracker.initialize(first_frame, [x, y, w, h])
for frame in frames:
    x, y, w, h = tracker.track(frame)
```

## Performance

Host: Intel Core i5-12500, 32 GB, Ubuntu 22.04. Card: Axelera Edge 130p, one AIPU core.
Voyager SDK 1.9.0. All numbers are from `benchmark.py` on 1280x720 frames. The model always sees the
same fixed-size crops, so the numbers do not depend on the video.

| Model | Device FPS | Device latency mean / p95 (ms) | End-to-end FPS | End-to-end latency mean / p95 (ms) |
|---|---|---|---|---|
| OSTrack-256 | 25.2 | 39.67 / 39.99 | 24.6 | 40.72 / 40.99 |

* **Device**: one dispatch of the compiled model (the time on Metis plus the PCIe transfer and
  runtime call), inputs already prepared.
* **End-to-end**: one tracked frame from a decoded 1280x720 frame in memory: crop, int8
  quantization, dispatch and box decode.

```bash
python benchmark.py --video my_clip.mp4 --init-bbox x,y,w,h    # prints this table, writes benchmark_results.json
```

## How it works

[IMPLEMENTATION.md](IMPLEMENTATION.md) covers the host/device split and the artifact layout.

## License

OSTrack and its checkpoints are released by Botao Ye under the MIT license, kept here as
[LICENSE](LICENSE).
