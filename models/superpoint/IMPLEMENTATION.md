# SuperPoint: implementation notes

How keypoint detection is split between the host and the Metis AIPU, how the four cores are used,
and how the demo links keypoints into tracks. For installation and usage, see [README.md](README.md).

## Model in one paragraph

SuperPoint is a VGG-style encoder (8 convolutions, 3 max-pools, stride 8) with two heads on the
1/8-resolution feature map: a 65-channel keypoint head (one logit for each pixel of an 8x8 cell, plus a
"no keypoint" bin) and a 256-channel descriptor head. A softmax over the 65 channels, with the bin
dropped and the 64 values put back on their pixels, gives a full-resolution keypoint confidence map;
keypoints are its local maxima, and each keypoint's descriptor is interpolated from the descriptor map.
The weights are rpautrat/SuperPoint's MIT-licensed model (`superpoint_v6_from_tf.pth`), in which each
convolution is followed by ReLU and then batch normalization. The compiled graph is the encoder and
both heads, up to the raw logits and the raw descriptor map.

## Dataflow

```
 host                                       Metis (4 AIPU cores, one instance each)         host
 ----                                       ---------------------------------------         ----
 frame -> resize 640x480 (area), grayscale
 -> int8 quantize, pad    ----------------->  SuperPoint encoder + heads, int8  ------->  dequantize; softmax over 65,
    (1, 482, 672, 2) int8                     score logits  (1, 60, 80, 65)               drop the bin, 8x8 pixel-shuffle
                                              descriptors   (1, 60, 80, 256)              -> heatmap (480, 640);
                                                                                          NMS, threshold, border;
                                                                                          bilinear descriptor sampling
                                                                                                    |
      frames N .. N+7 in flight on 4 instances, results in frame order                              v
                                                                         keypoints (N, 2) + descriptors (N, 256)
                                                                         -> match with the previous frame (mutual NN)
                                                                         -> extend / start tracks -> draw
```

## Per-frame host work

**Before the dispatch** (`SuperPoint.to_gray`, `preprocess`):

* The frame is resized to 640x480 (area interpolation, no letterbox) and converted to grayscale.
* The pixels are scaled to [0, 1] and quantized with the input's scale and zero point in one
  multiply-add, `round(gray / 255 / scale + zero_point)`, into channel 0 of the instance's
  `(1, 482, 672, 2)` input buffer. The buffer is filled with the zero point once, so the padding never
  changes. The second channel stays at the zero point: its first-convolution weights are zero, and it
  exists so the first convolution can be dense-packed on Metis.

**After the dispatch** (`SuperPoint.postprocess`, `heatmap_from_logits`, `select_keypoints`,
`sample_descriptors`):

* The two outputs are told apart by their unpadded channel count (65 and 256), because the compiler
  may reorder them. The score logits are cropped from their 128 padded channels and dequantized.
* Softmax over the 65 logits of each cell, drop the "no keypoint" bin, and put the 64 values of each
  cell on its 8x8 pixels: the `(480, 640)` confidence heatmap.
* Keypoint selection follows rpautrat/SuperPoint's post-processing, with its defaults, as our own
  NumPy/OpenCV code: NMS with radius 4 (a 9x9 window; the local maxima, then two rounds that suppress
  the neighbourhood of the maxima found so far and add the maxima of what is left; the max filters run
  as `cv2.dilate`), drop keypoints within 4 px of the border, and keep those with a confidence above
  0.005, sorted by confidence (optionally capped with `--max-keypoints`; upstream keeps all).
* Descriptors, as rpautrat/SuperPoint samples them: cell (i, j) of the descriptor map is centred on
  pixel (8 j + 3.5, 8 i + 3.5), so a keypoint at x lies at cell coordinate (x + 0.5) / 8 - 0.5. The
  four cells around it are dequantized and L2-normalized, blended bilinearly, and normalized again.
  This equals normalizing the whole descriptor map and sampling it, while touching only 4 cells per
  keypoint.
* Applied to the float network outputs, this decoding returns the same keypoints and descriptors as
  rpautrat/SuperPoint's `forward()`.

The host work is NumPy and OpenCV only: about 9 ms per frame on the reference host, before and
after the dispatch together, for about 1000 keypoints.

## Tracking (`pipeline.py`)

`pipeline.py` links the detections of consecutive frames into short point tracks:

* **Matching** (`match_descriptors`): the current frame's descriptors against the previous frame's,
  one matrix product. A pair is kept if each is the other's nearest neighbour, their L2 distance,
  `sqrt(2 - 2 a.b)` for unit vectors, is below `--match-threshold` (0.7), and it is below `--ratio`
  (0.9) times the distance to the second-nearest neighbour (Lowe's ratio test).
* **Outliers** (`geometric_inliers`): a match that moves more than `--max-step` (40 px) is dropped,
  and of the rest, those farther than `--ransac-px` (1 px) from the epipolar lines of a fundamental
  matrix fitted by RANSAC (`cv2.findFundamentalMat`). This removes the long false matches between
  repeated structures, such as windows or road markings, and between sky and road.
* **Tracks** (`KeypointTracks`): every keypoint carries a track id. A matched keypoint inherits its
  partner's id; any other keypoint gets a new one. A track therefore ends the first frame it is not
  matched and never has gaps. The keypoints and ids of the last `--history` (5) frames are kept.
* **Drawing**: the tracks that reach the current frame with at least `--min-track` (3) points are
  thinned to the longest one per `--track-spacing` (12 px) cell (`thin_tracks`), then drawn as
  polylines through their points on the frame resized to `--display-height` (720 px), coloured by
  length on a jet scale (blue: 3 points, red: 5), with a white dot on the newest point. The overlay
  counts all tracks, before thinning.
* **Second panel** (`--right`, off by default): the confidence heatmap on a log scale from 0.001 to 1
  (inferno colormap), each value widened to 3x3 px so the peaks survive downscaling; or, with
  `--right detections`, the keypoints drawn on the frame.

## Using the four cores

The compiled model is a 1-core build. `SuperPoint` opens one connection per instance, each with one
sub-device, and loads one instance of the model on each (`num_instances`, default 4). Each instance has
its own input and output buffers, so instances can run from different threads at once.

`detect_stream(frames)` runs one worker thread per instance and keeps up to two frames per instance in
flight; the results come back in input order. The device call and most of the NumPy/OpenCV decoding
release the GIL, so the decoding of one frame overlaps the device work and decoding of the others.
Tracking needs frames in order, so it stays on the main thread.

On the reference host this gives 191 frames per second for detection on four cores, against 57 on one
core; with tracking added, 104. `pipeline.py` is bound by the host (decoding, matching, drawing, video
encoding), not by Metis: with all of that it runs at about 64 FPS on four cores and 54 on one (the 960x720 demo clip, drawn at 720 px). `pipeline.py` and `benchmark.py` limit BLAS to one thread: a multi-threaded BLAS
competes with the detector threads for the CPU and more than halves the end-to-end rate.

## Artifact layout

```
compiled_artifacts/
└── superpoint_c1/               SuperPoint encoder and heads, int8, 1-core build
    ├── model.json               graph, tensor shapes, quantization parameters
    ├── manifest.json
    ├── kernel_function.elf      the compiled kernel (and its source, kernel_function.c)
    └── pool_ddr_const.bin, pool_l2_const.bin   weights and constants
```

## Runtime dependencies

`axelera-rt` 1.9.0, NumPy and OpenCV. No model checkpoint is downloaded at runtime.
