# ADNet lane detection

ADNet-R18 ([paper](https://arxiv.org/abs/2308.10481), [Sephirex-X/ADNet](https://github.com/Sephirex-X/ADNet),
ICCV 2023) finds the painted lane lines in a front-camera (dashcam) frame: from the road region of
the frame, resized to 800x320, it predicts where lanes start and in which direction they go, turns
the 100 strongest start points into straight-line anchors and regresses the lane shape along each
one. Output: up to 5 lanes per frame, each a polyline in frame pixels. Three int8 conv models run on
the card (99.7% of the operations); the attention block, deformable conv, anchor building, ROI
sampling and lane NMS run on the host.

> ⚠️ **Automotive use is early experimental research.** This model is trained on road lanes and the
> demo uses a highway video, but any automotive use of it is strictly early, experimental research
> and is not a production offering. It has not been validated for use in vehicles.

| Folder | Accelerator | SDK | Model FPS (slowest graph x its cores) | Device compute, one frame | Pipeline FPS, 8 in flight* |
|---|---|---|---|---|---|
| [metis/](metis) | Axelera Edge 130p (Metis, 4 cores) | 1.9.0 | 885.6 (backbone: 442.8 x 2) | 2.77 ms | 453.2 |

\* Indicative: `pipeline.py` is provided for demonstration purposes and is not optimized.

The columns, host and card are explained in [metis/README.md](metis/README.md#performance).
