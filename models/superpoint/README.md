# SuperPoint keypoint detection and tracking

<img src="assets/demo.gif" width="100%" alt="SuperPoint int8 on the Axelera Edge 130p: keypoint tracks over a street scene">
*SuperPoint int8 on an Axelera Edge 130p, one instance on each of the four AIPU cores, produced by
`pipeline.py` with its default settings. Keypoints are linked into short tracks by descriptor
matching from frame to frame, with outliers removed, while the camera drives down a street. Each
track is coloured by its length in frames.*

## Task

Keypoint detection and description: find distinctive points in an image and describe each with a
vector that stays similar when the same point is seen again from another view. Matching these
descriptors between frames gives sparse point tracks, the input of visual odometry, SLAM and
structure from motion.

[SuperPoint](https://arxiv.org/abs/1712.07629) (DeTone, Malisiewicz and Rabinovich, 2018) is a
self-supervised convolutional network: a VGG-style encoder with a keypoint head and a descriptor head.
For a 640x480 grayscale frame it returns a per-pixel keypoint confidence and a 256-d descriptor per
8x8 cell, from which the host picks the keypoints and samples their descriptors. The weights are the
MIT-licensed SuperPoint released by
[rpautrat/SuperPoint](https://github.com/rpautrat/SuperPoint) (`superpoint_v6_from_tf.pth`, a PyTorch
port of its TensorFlow model), and the host decoding follows that repo's post-processing.

| Stage | Metis | Host |
|---|---|---|
| Detect | SuperPoint encoder and both heads, int8, **1 AIPU core per instance** | resize, grayscale, int8 quantize; softmax, NMS, threshold, descriptor sampling |
| Track | | mutual nearest-neighbour descriptor matching with the previous frame, track bookkeeping, drawing |

The compiled model is a 1-core build. Frames are independent for the detector, so the model loads
one instance on each of the card's four AIPU cores and keeps several frames in flight; tracking then
runs in frame order on the host.

`pipeline.py` turns the detections into short point tracks: each keypoint is matched to the previous
frame's keypoints by mutual nearest neighbour in descriptor space (L2 distance below 0.7, and below
0.9 times the distance to the second-nearest neighbour). Matches that move more than 40 px, or that
do not fit the frame-to-frame epipolar geometry (a fundamental matrix fitted by RANSAC), are
dropped. A match continues the partner's track, otherwise a new track starts. Tracks keep the last 5
frames. Those of at least 3 points that reach the current frame are drawn, coloured by length,
with at most one track per 12x12 px cell so the picture stays readable.

## Install

You need an Axelera Edge 130p with the `metis-dkms` driver (see the Voyager SDK
[install guide](https://github.com/axelera-ai-hub/voyager-sdk/blob/v1.9.0/docs/user-guides/sdk-install.md)) and
Python 3.10.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # axelera-rt 1.9.0, NumPy, OpenCV
./scripts/fetch_artifacts.sh
```

`fetch_artifacts.sh` downloads the compiled model into `compiled_artifacts/`. It reads from
`$AXELERATE_URL` (default `https://media.axelera.ai/artifacts/experimental/axelerate/v2`) and needs `curl`. No sample video
is included: bring your own clip.

## Quick start

Track keypoints through your own video, or a folder of images:

```bash
python pipeline.py --input my_clip.mp4 --out tracks.mp4
python pipeline.py --input my_frames/ --out tracks.mp4
```

The output shows the tracks over the frame, 720 px high. `--right heatmap` adds the detector's
keypoint confidence next to it, and `--right detections` adds the detected keypoints. A camera (needs
a display; `q` quits; `--show-fps` draws the end-to-end frame rate):

```bash
python pipeline.py --camera 0 --show
```

Every frame is resized to the 640x480 model frame without letterboxing. The main options, with their
defaults:

| Option | Default | Meaning |
|---|---|---|
| `--nms-radius` | 4 | keypoint non-maximum suppression radius, px (at least 1) |
| `--keypoint-threshold` | 0.005 | minimum keypoint confidence |
| `--max-keypoints` | 0 | keep at most this many keypoints per frame (0: all) |
| `--match-threshold` | 0.7 | maximum L2 distance between matched descriptors |
| `--ratio` | 0.9 | ratio test: nearest distance below this times the second nearest (1: off) |
| `--max-step` | 40 | drop matches that move more than this many px between frames |
| `--ransac-px` | 1 | drop matches farther than this from the RANSAC epipolar geometry, px (0: off) |
| `--history` | 5 | frames a track remembers (its maximum drawn length) |
| `--min-track` | 3 | draw tracks of at least this many points |
| `--track-spacing` | 12 | draw at most one track per cell of this many px (0: all) |
| `--display-height` | 720 | height of the drawn view, px |
| `--right` | `none` | second panel: `none`, `heatmap` or `detections` |
| `--num-cores` | 4 | AIPU cores for the detector, one instance each |
| `--width`, `--height` | 640, 480 | model input size; must match the compiled model |

From Python:

```python
import cv2
import model

with model.load_model() as sp:                       # one instance per AIPU core
    feat = sp.detect(cv2.imread("image.jpg"))        # in the 640x480 model frame
    print(len(feat), "keypoints")                    # feat.keypoints (N, 2), feat.scores (N,)
    print(feat.descriptors.shape)                    # (N, 256), unit length
    frames = [cv2.imread(f"frames/{i:04d}.png") for i in range(100)]
    for feat in sp.detect_stream(frames):            # all cores, results in input order
        ...
```

Leaving the `with` block releases the card. Without it, call `sp.close()`.

## Performance

Host: Intel Core i5-12500, 32 GB, Ubuntu 22.04. Card: Axelera Edge 130p. Voyager SDK 1.9.0
(`axelera-rt==1.9.0`). All numbers are from `benchmark.py` on the clip in the demo above (300 frames,
640x480, a median of 1032 keypoints per frame), decoded into memory first.

| | Latency mean / p95 (ms) | Frames per second |
|---|---|---|
| Device, 1 core | 8.89 / 9.12 | 112.5 |
| Device, 4 cores | 13.83 / 14.67 | 288.6 |
| Detect, 1 core | 17.47 / 20.18 | 57.3 |
| Detect, 4 cores | 20.83 / 24.96 | 191.3 |
| Track (host) | 8.52 / 14.79 | 117.4 |
| **Detect + track, 4 cores** | 26.92 / 35.39 | **104.3** |

* **Device**: one dispatch of the compiled model (the time on Metis plus the PCIe transfer and runtime
  call), input already prepared. With 4 cores, four instances dispatch at the same time; the latency
  is per dispatch and the frames per second the total.
* **Detect**: a frame to keypoints and descriptors: resize, grayscale, int8 quantize, the dispatch, and
  the host decoding. With 4 cores, frames are spread over the four instances, as `pipeline.py` does.
* **Track**: one tracker step: descriptor matching against the previous frame, outlier rejection
  (ratio test, step cap, RANSAC) and collecting the tracks to draw.
* **Detect + track**: both, as `pipeline.py` runs them, without drawing and writing the video.

With 4 cores the host work (decoding, then the tracker's descriptor matching), not Metis, sets the
frame rate; both grow with the number of keypoints. `pipeline.py`, with video decoding,
drawing and writing the output included, runs at about 64 FPS end to end on the same street, at
960x720.

```bash
python benchmark.py --input my_clip.mp4      # prints this table, writes benchmark_results.json
```

## How it works

[IMPLEMENTATION.md](IMPLEMENTATION.md) covers the host/device split, the decoding and tracking steps,
the device input and output layouts, and the artifact layout.

## License

The SuperPoint weights and the model definition they were exported from are from
[rpautrat/SuperPoint](https://github.com/rpautrat/SuperPoint), released under the MIT License; the
compiled model is derived from them, so their license is included here as [LICENSE](LICENSE). The rest
of this directory is under this repo's Apache License 2.0.
