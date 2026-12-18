# Models

Each directory below is a self-contained model deliverable for the Axelera Metis AIPU.
Every one follows the same layout, so once you know one, you know them all.

| Model | Task | Directory |
|---|---|---|
| ADNet-R18 | Lane detection | [adnet/](adnet/) |
| DINOv3 ViT-S/16, ViT-B/16 | Image features: CLS embedding and dense patch features | [dinov3/](dinov3/) |
| MixFormerV2 | Single-object tracking | [mixformerv2/](mixformerv2/) |
| OSTrack | Single-object tracking | [ostrack/](ostrack/) |
| SiamRPN++ | Single-object tracking | [siamrpn_pp/](siamrpn_pp/) |
| SuperPoint | Keypoint detection, description and frame-to-frame tracking | [superpoint/](superpoint/) |
| ViTPose-B | Top-down human pose estimation (17 keypoints) | [vitpose/](vitpose/) |

All performance numbers in the model READMEs come from the same host and card, using Voyager SDK 1.9.0:

| | |
|---|---|
| Host | Intel Core i5-12500 (6 cores / 12 threads), 32 GB RAM, Ubuntu 22.04, kernel 6.8 |
| Card | Axelera Edge 130p (`axdevice` board model `pcie`), 800 MHz |
| Driver / firmware | `metis-dkms` 1.7.16, flashed firmware 1.8.0, board controller 7.4 |
| SDK | Voyager SDK 1.9.0 (`axelera-rt==1.9.0`, `axelera-devkit==1.9.0`) |

ADNet-R18 was measured on another host with the same card and SDK (Intel Core i9-14900, Ubuntu 24.04); its README names it.

## Layout of a model directory

Every model is split by accelerator, even when only one accelerator exists:

```
<model>/
├── README.md            # index: one paragraph, one row per accelerator folder (no accuracy)
├── metis/               # the model for Metis (tree below)
└── europa/              # the model for Europa, when there is one
```

Nothing else goes in `<model>/`. Each accelerator folder holds:

```
<model>/<accelerator>/
├── README.md            # what the user sees first (structure below)
├── IMPLEMENTATION.md    # how it works: host/device split, data flow, host-side processing
├── requirements.txt     # everything needed to RUN, installs into an empty venv (incl. axelera-rt)
├── model.py             # the model: loads the compiled Metis model(s), pre/post-processing, a small infer API
├── pipeline.py          # the end-to-end application: media source -> model -> visualisation / output file
├── benchmark.py         # produces every number in the README's Performance section
├── scripts/fetch_artifacts.sh  # downloads the prebuilt compiled model
└── assets/              # demo gif / image used in the README
```

Models can have extra helper modules, but `model.py`, `pipeline.py` and `benchmark.py` are always the entry points.
Models added before the accelerator split still use the flat `<model>/` layout until they are moved.

### README.md structure

1. Title, then a **demo** of the model running on the AIPU.
2. **Task**: what the model does, its inputs and outputs, and the upstream paper and repo.
3. **Install**: create an empty venv, `pip install -r requirements.txt`, fetch the compiled model.
4. **Quick start**: running `pipeline.py` on your own video or camera, and a short Python example.
5. **Performance**: FPS and latency measured with `benchmark.py`, naming the host, card and SDK
   version. Single-object trackers run on one AIPU core, because each frame depends on the
   previous result.
6. **How it works**: a link to `IMPLEMENTATION.md` (host/device split, data flow, artifact layout).

### Install convention

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # pulls axelera-rt from Axelera's public pip index
./scripts/fetch_artifacts.sh       # downloads the compiled model into compiled_artifacts/
```

The Metis driver (`metis-dkms`) is a system package and must be installed separately. See the Voyager SDK [install guide](https://github.com/axelera-ai-hub/voyager-sdk/blob/v1.9.0/docs/user-guides/sdk-install.md).
