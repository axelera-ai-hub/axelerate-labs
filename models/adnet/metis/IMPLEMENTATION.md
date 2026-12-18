# ADNet: implementation notes

How the lane detector is split between the host and the Metis AIPU, and how frames flow through it.

## Model in one paragraph

ADNet ([paper](https://arxiv.org/abs/2308.10481), [code](https://github.com/Sephirex-X/ADNet))
looks at the road region of a frame, resized to 800x320 (BGR, divided by 255). A ResNet-18
backbone and an FPN, whose top level goes through a Large Kernel Attention block (depthwise
convolutions, LayerNorm and a GELU MLP), give feature maps at 1/8 and 1/32 of the input. Two heads
on the 1/8 map predict a heatmap of lane start points and a lane angle per pixel (40x100). The
strongest 100 start points become straight-line anchors, 72 points each, evenly spaced in y. A
deformable 3x3 conv, steered by offsets predicted from the heatmaps, refines the 1/32 map (10x25);
each anchor samples it at its 72 points (bilinear), and a small ROI head (a 9x1 conv, a linear
layer, LayerNorm) classifies the anchor as lane or not and regresses its length and the x offset
of each of the 72 points. Lane NMS keeps up to 5 lanes, which are mapped back to frame pixels.

## Architecture at a glance

| Part | Type | Size | Runs on |
|---|---|---|---|
| ResNet-18 backbone + FPN lateral convs (M1) | CNN | 18.62 GOPs | card |
| FPN attention block (LKA) + top-down adds (H1) | CNN (depthwise) + LayerNorm, GELU | 10x25x64 | host |
| FPN level 0 + start-point heads + offset convs (M2) | CNN | 0.89 GOPs | card |
| FPN level 2 + deformable conv, anchors, ROI sampling (H2) | CNN + rule-based | 10x25x64, 100 anchors | host |
| ROI head: 9x1 conv + linear as a 72x1 conv (M3) | CNN | 0.59 GOPs (100 anchors) | card |
| LayerNorm, class and regression layers, lane NMS (H3) | MLP + rule-based | 100 x 64 | host |

```mermaid
flowchart TD
  in["Road region<br/>800x320 BGR"]:::io --> m1["M1 backbone<br/>CNN, ResNet-18 + FPN laterals"]:::cnn
  m1 --> h1["H1 attention block<br/>depthwise CNN + LayerNorm, GELU"]:::cnn
  h1 --> m2["M2 heads<br/>CNN, heatmap + angle + offsets"]:::cnn
  h1 --> h2["H2 deformable conv + anchors<br/>CNN + rule-based, 100 anchors"]:::io
  m2 --> h2
  h2 --> m3["M3 ROI head<br/>CNN, 9x1 + 72x1 conv"]:::cnn
  m3 --> h3["H3 classifier + lane NMS<br/>MLP + rule-based"]:::mlp
  h3 --> out["Up to 5 lanes<br/>frame pixels"]:::io
  classDef cnn fill:#E1F5EE,stroke:#5DCAA5,color:#085041
  classDef mlp fill:#FDF1E1,stroke:#E8B46A,color:#5C3A06
  classDef io fill:#F1EFE8,stroke:#B4B2A9,color:#444441
```

Green: CNN. Orange: MLP. Grey: I/O and rule-based logic. Per frame, Metis runs 20.10 GOPs (2 x MACs:
M1 18.62, M2 0.89, M3 0.59) and the host 0.065 GOPs, so 99.7% of the operations run on Metis.

## Dataflow

```
 host (model.py)                                 Metis (three .axm models, one core each copy)
 ---------------                                 ---------------------------------------------
 decoded frame (I420) -> RoadCrop: crop the
 road rows of the planes, BGR, 800x320  ------>  M1 backbone (2 cores)
                                                 ResNet-18 + FPN lateral 1x1 convs
 H1: attention block on lat5, FPN         <----  lat3 40x100, lat4 20x50, lat5 10x25 (x64)
 top-down adds (nearest 2x)
 -> s3 40x100x64  ---------------------------->  M2 heads (1 core)
                                                 FPN conv level 0, start-point heatmap and
                                                 angle heads, deformable-offset convs
 H2: FPN conv level 2 on l5, deformable   <----  heatmap + angle 40x100, offsets 10x25x36
 conv, top-100 start points -> anchors,
 72 bilinear samples per anchor
 -> ROI 64x72x100  --------------------------->  M3 ROI head (1 core)
                                                 9x1 conv + BN + ReLU, linear 4608 -> 64
 H3: LayerNorm + ReLU, class and          <----  64 x 100
 regression layers, lane NMS, decode
 -> up to 5 lanes in frame pixels
```

- **Road crop** (`model.RoadCrop`): the decoder gives I420 frames. The road rows of the Y, U and V
  planes are cut out first, so only the crop (for example 280 of 720 rows) is converted to BGR,
  then resized to 800x320 (bilinear). The result is bit-identical to an OpenCV crop and resize of
  the BGR frame. A BGR NumPy frame (camera, `detect()`) is cropped and resized directly. `x`, `y`
  and `w` of the crop must be even and `h` a multiple of 4, because the colour planes are half size.
- **H1** (host): the attention block on the 10x25x64 top level (LayerNorm, a 5x5 depthwise conv,
  three pairs of 1xk / kx1 depthwise convs with k = 7, 11, 21, 1x1 convs, a gate, and a GELU MLP
  with a 3x3 depthwise conv), then the FPN top-down adds of the 2x nearest-upsampled maps.
- **H2** (host): the level-2 FPN conv (3x3, 64 -> 64 on 10x25) and the deformable conv (DCNv1, 2
  offset groups). The heatmap goes through a sigmoid; its 100 highest points become anchors:
  start (x, y), angle from the angle head, and 72 x positions on a straight line. Each anchor
  samples the refined map at its 72 points (bilinear, align corners, zero padding), laid out as
  one 64x72x100 image, the M3 input (the anchors on the width axis).
- **H3** (host): LayerNorm, ReLU, the 2-way class and 73-way regression layers (length and 72 x
  offsets), then the upstream lane NMS (score above 0.3, greedy, mean x distance under 45 pixels
  over the rows both lanes cover, at most 5 lanes) and the decode to frame pixels.
- **Host steps as TorchScript**: H1, H2 and H3 are each one TorchScript call
  (`host/h*_a100.pt`), which runs without holding the Python GIL, so several frames' host steps
  run in parallel on the worker threads. torch uses one thread per call.
- **int8 at the boundaries**: every Metis input and output is int8 with one scale and zero point
  per tensor. `pipeline.optimized()` fuses each model's input quantize, transpose and pad into one
  pass, and its output depad and dequantize.
- **500 anchors**: `--anchors 500` (the original model's setting) loads `m3_roi.axm` and
  `host/h*_a500.pt`. The ROI head input is then 5x wider, and the host steps do more work per frame.

## Pipeline

```mermaid
flowchart LR
  S["cv.create_source<br/>decode, I420"] --> RC["RoadCrop<br/>crop planes, BGR, 800x320"]
  RC --> TT["totensor"]
  TT --> M1["M1 on 2 cores"]
  M1 --> H1["H1 (TorchScript)"]
  H1 -->|s3| M2["M2 on 1 core"]
  H1 -->|l5| H2["H2 (TorchScript)"]
  M2 --> H2
  H2 -->|ROI| M3["M3 on 1 core"]
  H2 -->|anchors| H3["H3 (TorchScript)<br/>+ lane NMS"]
  M3 --> H3
  H3 --> D["draw + HUD<br/>writer thread / window"]
```

- The steps are one `axelera.runtime.op` pipeline. `pipeline.stream(frames, max_in_flight=8)`
  keeps up to 8 frames in it at once over a pool of 8 host worker threads
  (`scheduler.create(num_workers=8)`), and returns the results in frame order. The device calls
  are asynchronous inside the SDK scheduler.
- `core_allocation` pins the models: M1 on 2 cores, M2 and M3 on one core each, so each core holds
  one model and never switches.
- The main thread only draws; a writer thread encodes `--out`.

## FPS and latency shown

- The HUD shows the model, int8, the chip and its cores; no FPS by default. ADNet is a hybrid
  model (three compiled models with host steps between them), so the pipeline's rate is well below
  the model's (README, Performance). `--show-fps` adds the end-to-end FPS over the last 60 frames.
- `pipeline.py` ends with a summary line:

  ```
  frames <N>  e2e FPS <X>  latency p50 <Y> ms  p99 <Z> ms  in flight 8  anchors 100  (no drawing)
  ```

  FPS counts from the first result (the models load on the first frame); latency is from a frame
  leaving the decoder to its lanes, without the first 32 frames. With `--out`, `--gif` or `--show`
  the line says "drawing and writing included", and the FPS includes drawing and encoding.

## Artifact layout

```
compiled_artifacts/adnet_r18_metis/
  m1_backbone.axm        ResNet-18 + FPN laterals, 1-core build (loaded on 2 cores)
  m2_heads.axm           FPN level 0 + heads, 1-core build
  m3_roi_a100.axm        ROI head for 100 anchors (default), 1-core build
  m3_roi.axm             ROI head for 500 anchors, 1-core build
  host/h1_a100.pt        TorchScript: attention block + FPN top-down
  host/h2_a100.pt        TorchScript: FPN level 2, deformable conv, anchors, ROI sampling
  host/h3_a100.pt        TorchScript: LayerNorm, class and regression layers
  host/h{1,2,3}_a500.pt  the same for 500 anchors
  meta.json              SDK version the models were built with
```

Each 1-core build uses one core's share of the card's memory (`resources_used=0.25`, a quarter),
so the four model copies (2 + 1 + 1) fit on one card.

Runtime dependencies: `axelera-rt` 1.9.0, torch and torchvision (CPU wheels; torchvision provides
the deformable conv), NumPy and OpenCV.
