# ViTPose-B human pose estimation

<img src="assets/demo.gif" width="100%" alt="ViTPose-B int8 on the Axelera Edge 130p: 17 keypoints on each of three dancers">
*ViTPose-B int8 on an Axelera Edge 130p, posing three people dancing, produced by `pipeline.py`.
The overlay shows how many people were posed and the pose rate.*

## Task

Top-down 2D human pose estimation: given a box around a person, the model returns 17 body
keypoints (nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles), each with an `(x, y)`
position in the frame and a score.

[ViTPose](https://arxiv.org/abs/2204.12484) ([ViTAE-Transformer/ViTPose](https://github.com/ViTAE-Transformer/ViTPose))
runs a plain ViT-B/16 over a 256x192 crop of the person and decodes the patch tokens into one
heatmap per keypoint with a small "simple" head. The weights are
[`usyd-community/vitpose-base-simple`](https://huggingface.co/usyd-community/vitpose-base-simple).

* **Input**: an RGB frame and one `[x, y, w, h]` box per person.
* **Output**: per person, 17 keypoints in frame pixels and 17 scores.
* On Metis: the 12 transformer blocks and the final norm, int8, in one dispatch per person on 4 AI
  cores. On the host: the affine crop, the patch embedding, the head and the keypoint decode. See
  [IMPLEMENTATION.md](IMPLEMENTATION.md).
* ViTPose needs person boxes. `pipeline.py` finds them with a person detector (RT-DETR R50) that
  runs on the host CPU and is not part of the model; in your own application you bring the boxes.

## Install

Needs an Axelera Edge 130p with the `metis-dkms` driver installed (see the Voyager SDK
[install guide](https://github.com/axelera-ai-hub/voyager-sdk/blob/v1.9.0/docs/user-guides/sdk-install.md)).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # axelera-rt 1.9.0, NumPy, OpenCV; CPU PyTorch + transformers for the detector
./scripts/fetch_artifacts.sh
```

`fetch_artifacts.sh` downloads the compiled model into `compiled_artifacts/`. It reads from
`$AXELERATE_URL` (default `https://media.axelera.ai/artifacts/experimental/axelerate/v2`) and needs `curl`. The person detector's weights are downloaded from Hugging Face on first use. No sample
video is included: bring your own clip.

## Quick start

Pose everyone in your own video:

```bash
python pipeline.py --video my_clip.mp4 --out posed.mp4
```

A camera (needs a display):

```bash
python pipeline.py --camera 0 --show
```

`--max-people` (default 8) caps how many people are posed per frame, largest first.

From Python, with your own person boxes:

```python
import cv2
import model

pose = model.load_model()
rgb = cv2.cvtColor(cv2.imread("people.jpg"), cv2.COLOR_BGR2RGB)
for keypoints, scores in pose.predict(rgb, [[70, 190, 64, 112], [140, 191, 72, 108]]):
    print(dict(zip(model.KEYPOINTS, keypoints.round(1).tolist())))
pose.release()
```

## Performance

Host: Intel Core i5-12500, 32 GB, Ubuntu 22.04. Card: Axelera Edge 130p, 4 AI cores. Voyager SDK
1.9.0. All numbers are from `benchmark.py`, per person at batch 1. Every person is cropped to the
same 256x192 input, so the numbers do not depend on the video.

| | Latency mean / p95 (ms) | People per second |
|---|---|---|
| Device | 12.94 / 13.27 | 77.3 |
| Model | 15.48 / 15.75 | 64.6 |
| Per person | 17.07 / 17.35 | 58.6 |

* **Device**: one dispatch of the compiled model (the time on Metis plus the PCIe transfer and
  runtime call), inputs already prepared.
* **Model**: a prepared crop to heatmaps: host patch embedding, the dispatch and the host head.
* **Per person**: a frame and a box to 17 keypoints: the affine crop, the model and the keypoint
  decode.

The person detector is not included: on the host CPU it takes far longer than posing a whole frame
of people, so `pipeline.py` runs at about 2 frames per second with three people per frame.

```bash
python benchmark.py --video my_clip.mp4      # prints this table, writes benchmark_results.json
```

## How it works

[IMPLEMENTATION.md](IMPLEMENTATION.md) covers the host/device split and the artifact layout.

## License

ViTPose is released under the Apache License 2.0, kept here as [LICENSE](LICENSE). The
`usyd-community/vitpose-base-simple` weights and the RT-DETR person detector
(`PekingU/rtdetr_r50vd_coco_o365`) are Apache-2.0 too.
