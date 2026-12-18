# ADNet lane detection

<img src="assets/demo.gif" width="100%" alt="ADNet-R18 int8 on the Axelera Edge 130p: lane lines drawn on a highway dashcam video">

*ADNet-R18 int8 on an Axelera Edge 130p (all 4 AIPU cores), finding the lane lines in a highway
dashcam video, produced by `pipeline.py`.*

## Task

Lane detection: given a front-camera (dashcam) frame, the model finds the painted lane lines on
the road, up to 5 per frame, each as a polyline in frame pixels. Retrained on its own images, the
same model can find other lines that machines follow, such as crop rows, floor lanes or power lines.

> ⚠️ **Automotive use is early experimental research.** This model is trained on road lanes and the
> demo uses a highway video, but any automotive use of it is strictly early, experimental research
> and is not a production offering. It has not been validated for use in vehicles.

[ADNet](https://arxiv.org/abs/2308.10481) (ICCV 2023, [Sephirex-X/ADNet](https://github.com/Sephirex-X/ADNet))
is an anchor-based lane detector: it predicts where lanes start in the image and in which
direction they go, turns the strongest start points into straight-line anchors, samples features
along each anchor and regresses the lane shape from them. This is the ResNet-18 model released by
the authors.

* **Input**: a BGR frame and the road region the model looks at (`crop`, x, y, w, h), resized to
  800x320.
* **Output**: up to 5 lanes, each a `(K, 2)` array of `(x, y)` frame pixels.
* On Metis: the ResNet-18 backbone with the FPN laterals, the start-point heads and the lane ROI
  head, int8, as three compiled models (99.7% of the operations). On the host: the road crop, the
  FPN attention block, the deformable conv, anchor building and ROI sampling, the classifier and
  lane NMS. See [IMPLEMENTATION.md](IMPLEMENTATION.md).
* Frames are independent, so several are in flight at once over the 4 AIPU cores: the backbone on
  2 cores, the start-point heads and the ROI head on 1 core each.
* The model finds lane lines only: it does not tell solid from dashed lines, and does not detect
  vehicles or signs.

**How it works, in plain words:**
1. The host cuts the strip of road between the horizon and the bonnet out of the frame and shrinks
   it to 800x320 pixels.
2. Metis looks at the strip and marks where lane lines start and which way they point.
3. The host draws a straight guess from each of the 100 strongest starts; Metis checks each guess
   against the picture; the host keeps the lines that are real, merges duplicates and maps them
   back onto the frame.

## Install

Needs an Axelera Edge 130p with the `metis-dkms` driver installed (see the Voyager SDK
[install guide](https://github.com/axelera-ai-hub/voyager-sdk/blob/v1.9.0/docs/user-guides/sdk-install.md)).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # axelera-rt 1.9.0, torch and torchvision (CPU), NumPy, OpenCV
./scripts/fetch_artifacts.sh
```

`fetch_artifacts.sh` downloads the compiled model into `compiled_artifacts/`. It reads from
`$AXELERATE_URL` (default `https://media.axelera.ai/artifacts/experimental/axelerate`) and needs
`curl`. No sample video is included: bring your own dashcam clip.

## Quick start

Find the lanes in your own dashcam video:

```bash
python pipeline.py --video my_drive.mp4 --out lanes.mp4
```

`--crop x,y,w,h` is the road region the model sees, in frame pixels. It should start just below
the horizon, end just above the bonnet and span the full width; x, y and w must be even and h a
multiple of 4. The default, `0,400,1280,280`, fits a 1280x720 frame with the horizon a little above
the middle. Add `--show-crop` to draw it, and adjust it for your camera: a wrong crop gives wrong
lanes. The demo above uses `--crop 0,420,1280,200`.

The run ends with a summary line:

```
frames <N>  e2e FPS <X>  latency p50 <Y> ms  p99 <Z> ms  in flight 8  anchors 100  (no drawing)
```

With `--out`, `--gif` or `--show`, drawing and encoding are part of the timed loop and the line
says so.

A camera (needs a display):

```bash
python pipeline.py --camera 0 --show
```

`--anchors 500` keeps 500 start points per frame, as the original model does; it is slower.

From Python:

```python
import cv2
import model

det = model.load_model(crop=(0, 400, 1280, 280))
frame = cv2.imread("road.jpg")                      # 1280x720 BGR
lanes = det.detect(frame)                           # list of (K, 2) arrays, frame pixels
model.draw_lanes(frame, lanes)
cv2.imwrite("lanes.jpg", frame)
det.release()
```

For video, `det.stream(frames)` keeps 8 frames in flight and yields `(frame, lanes)` in order, as
`pipeline.py` does.

## Performance

**Metis.** Host: Intel Core i9-14900 (32 threads), Ubuntu 24.04. Card: Axelera Edge 130p (one Metis
chip, 4 AIPU cores, 800 MHz). Voyager SDK 1.9.0 (`axelera-rt==1.9.0`). Frames: the 1280x720 clip in
the demo above, road crop `0,420,1280,200`, 600 frames decoded up front. Every number is from
`benchmark.py`.

| Anchors | Model FPS (slowest graph x its cores) | Device compute, one frame (ms) | Pipeline FPS, 8 in flight* | Pipeline latency under load (ms)* |
|---|---|---|---|---|
| 100 | 885.6 (backbone: 442.8 x 2) | 2.77 | 453.2 | 17.33 |

\* Indicative: `pipeline.py` is provided for demonstration purposes and is not optimized. With a
strong enough host, the pipeline can run at the model FPS.

* **Model FPS**: the rate of the model on Metis. ADNet runs three compiled models per frame with host
  steps between them; the slowest, the backbone, runs 442.8 frames per second on one AIPU core
  (device FPS from the card's own tracer, `axrunmodel`), and the pipeline gives it 2 cores. The heads
  (3178.5 on 1 core) and the ROI head (5014.1 on 1 core) are faster. Host steps not included.
* **Device compute, one frame**: the time the three compiled models spend on Metis for one frame,
  one AIPU core each: backbone 2.26, heads 0.31, ROI head 0.20.
* **Pipeline FPS, 8 in flight**: a decoded frame in memory to the drawn lanes, 8 frames in the
  pipeline at once as `pipeline.py` runs: road crop and resize, the three compiled models, the host
  steps between them (attention block, deformable conv, anchors, ROI sampling), lane NMS and
  drawing; frames over wall time.
* **Pipeline latency under load**: per frame in that run, median.

The pipeline reaches about half the model FPS because the host steps take most of each frame: one
frame at a time, a frame takes 11.34 ms, of which Metis computes for 2.77 ms; the PCIe transfers and
runtime calls take 1.90 ms and the host steps 6.67 ms.

```bash
python benchmark.py --video my_drive.mp4 --crop 0,420,1280,200   # prints this table, writes benchmark_results.json
```

### Tested on

| Item | Version |
|---|---|
| OS | Ubuntu 24.04.5 LTS, kernel 6.8.0-146-generic |
| Python | 3.12.3 |
| SDK | Voyager SDK 1.9.0 (axelera-rt 1.9.0, torch 2.9.1, torchvision 0.24.1) |
| CPU | Intel Core i9-14900 (32 threads), 31 GB RAM |
| Card | Axelera Edge 130p, 4 GiB, PCIe 8.0 GT/s x4, flashed firmware 1.7.0, runtime firmware v1.9.0, board controller 7.4, 800 MHz |

All numbers in this README were measured on this setup.

## How it works

[IMPLEMENTATION.md](IMPLEMENTATION.md) covers the host/device split, the data flow and the
artifact layout.

## License

ADNet is released under the Apache License 2.0, kept here as [LICENSE](LICENSE). The ResNet-18
weights are released by the authors in the same repository.
