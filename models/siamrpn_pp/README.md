# SiamRPN++ single-object tracking

<img src="assets/demo.gif" width="100%" alt="SiamRPN++ following one deer in a running herd, int8 on the Axelera Edge 130p">
*SiamRPN++ (`r50_lt`), the whole network int8 on one AIPU core of an Axelera Edge 130p, following
one deer through a running herd, produced by `pipeline.py`. The small box is the target, the large
box is the region searched in that frame.*

## Task

Single-object tracking: you give the tracker a box around an object in the first frame, and it
follows that object through the rest of the video, returning one box and a confidence score per
frame. There is no class list; whatever is inside the first box is the target.

SiamRPN++ ([paper](https://arxiv.org/abs/1812.11703), [STVIR/pysot](https://github.com/STVIR/pysot))
is a Siamese tracker. A ResNet-50 encodes a 127 px template crop around the initial box once, and
a 255 px search crop around the last position every frame. The template features become the
weights of a depthwise cross-correlation over the search features, at three depths of the
network, and region-proposal heads turn the correlation maps into a score and a box offset for
each of 5 anchor shapes at each of 25x25 positions.

Two pysot checkpoints are available as variants (`--variant`), with the same network structure and
pysot's own tracking settings for each:

| Variant | pysot checkpoint | Neck widths |
|---|---|---|
| `r50_lt` (default) | `siamrpn_r50_l234_dwxcorr_lt` | 128 / 256 / 512 |
| `r50` | `siamrpn_r50_l234_dwxcorr` | 256 / 256 / 256 |

* **Input**: video frames (BGR) and an initial `[x, y, w, h]` box.
* **Output**: one `[x, y, w, h]` box, a score and a state (`TRACKING`, `LOW CONF`, and with
  `--redetect` also `SEARCHING`) per frame.
* On Metis, int8: the template encoder (once per target), the search encoder and the
  cross-correlation head with the region-proposal heads (every frame). On the host: cropping, the
  int8 input lookup table and the anchor decode. No learned layer runs on the host, and there is
  no ONNX Runtime or PyTorch dependency. See [IMPLEMENTATION.md](IMPLEMENTATION.md).
* **One AIPU core.** Each frame's search crop is centred on the previous frame's result, so frame
  N cannot start before frame N-1 is done. The tracker therefore runs one frame at a time, on a
  single core.

## Install

Needs an Axelera Edge 130p with the `metis-dkms` driver installed (see the Voyager SDK
[install guide](https://github.com/axelera-ai-hub/voyager-sdk/blob/v1.9.0/docs/user-guides/sdk-install.md)).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # axelera-rt 1.9.0, OpenCV, NumPy, Pillow
./scripts/fetch_artifacts.sh        # both variants; ./scripts/fetch_artifacts.sh r50_lt for one
```

`fetch_artifacts.sh` downloads the compiled models into `compiled_artifacts/siamrpn_pp_r50_lt_c1/`
and `compiled_artifacts/siamrpn_pp_r50_c1/` and checks their SHA-256 sums. It reads from
`$AXELERATE_URL` (default `https://media.axelera.ai/artifacts/experimental/axelerate/v2`) and needs `curl`. No sample
video is included: bring your own clip.

## Quick start

Track an object through your own video: pass the target's box in the first frame as `x,y,w,h`:

```bash
python pipeline.py --video my_clip.mp4 --init-bbox 420,180,96,210 --out tracked.mp4 --csv tracked.csv
python pipeline.py --variant r50 --video my_clip.mp4 --init-bbox 420,180,96,210 --out tracked.mp4
```

A camera, drawing the initial box with the mouse (needs a display):

```bash
python pipeline.py --camera 0 --show
```

`--gif out.gif` writes a gif as well, and `--show-fps` draws the tracker's own rate on each frame.
Below `--conf-low` (default 0.8) the box is held where it was (`LOW CONF`). With `--redetect`, a target that drops below `--conf-low` counts as lost: the
tracker then searches a 2x2 grid of 255 px crops around the last position, one crop after
another on the same core, until the score exceeds `--conf-high` (default 0.985). Lost frames cost
four searches instead of one, so the frame rate drops while the target is lost.

From Python:

```python
import model

tracker = model.Tracker(model.load_model())          # load_model("r50"); model.TrackerConfig(redetect=True)
tracker.initialize(first_frame, [x, y, w, h])
for frame in frames:
    result = tracker.track(frame)                    # .bbox, .score, .state, .search_boxes, .timings
```

## Performance

Host: Intel Core i5-12500 (CPU governor `powersave`), 16 GB, Ubuntu 22.04 (kernel 5.19). Card:
Axelera Edge 130p, one AIPU core. Voyager SDK 1.9.0. All numbers are from `benchmark.py` on the
1280x720 clip in the demo above, with the default settings. The model always sees the same
fixed-size crops, so the device numbers do not depend on the video.

| Variant | Device FPS | Device latency mean / p95 (ms) | End-to-end FPS | End-to-end latency mean / p95 (ms) |
|---|---|---|---|---|
| `r50_lt` | 35.9 | 27.87 / 29.23 | 30.8 | 32.49 / 36.54 |
| `r50` | 44.3 | 22.58 / 24.33 | 37.8 | 26.45 / 30.45 |

| Variant | Search encoder mean / p95 (ms) | Cross-correlation head mean / p95 (ms) | `initialize()` mean (ms) |
|---|---|---|---|
| `r50_lt` | 17.61 / 18.07 | 10.26 / 11.33 | 437 |
| `r50` | 17.55 / 18.09 | 5.03 / 6.36 | 445 |

* **Device**: one frame on Metis, the search encoder and the cross-correlation head dispatches
  (the time on Metis plus the PCIe transfers and runtime calls), inputs already prepared.
* **End-to-end**: one tracked frame from a decoded 1280x720 frame in memory: crop, int8
  quantization, both dispatches and box decode.
* **`initialize()`**: once per target: the template crop, the template encoder, and switching
  the core from the template encoder to the search encoder and head.

```bash
python benchmark.py --video my_clip.mp4 --init-bbox x,y,w,h    # prints these tables, writes benchmark_results.json
```

The cross-correlation head runs on Metis so that the host does no neural-network work at all.
On a strong desktop CPU such as this i5-12500 the head is as fast or faster on the CPU; the
benefit is on a weak host such as a Raspberry Pi 5, where Metis does nearly all of the frame and
the tracker keeps the same frame rate as on the desktop.

## How it works

[IMPLEMENTATION.md](IMPLEMENTATION.md) covers the host/device split, the tracking loop and the
artifact layout.

## License

pysot and its model zoo checkpoints are released under the Apache 2.0 license, kept here as
[LICENSE](LICENSE) (also shipped with the compiled models).
