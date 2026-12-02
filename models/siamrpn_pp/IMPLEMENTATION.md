# SiamRPN++: implementation notes

How the tracker is split between the host and the Metis AIPU.

The tracker runs on **one AIPU core**. Each frame's search crop is centred on the previous
frame's result, so frame N cannot start before frame N-1 is finished, and there is nothing to
spread over more cores. All three compiled models are 1-core builds and use the same single
sub-device; `model.py` never holds more than one.

## Model in one paragraph

SiamRPN++ ([paper](https://arxiv.org/abs/1812.11703), [code](https://github.com/STVIR/pysot)) runs
one ResNet-50 on two crops: a 127x127 template
around the target (context of half the box perimeter) and a 255x255 search region around the last
position, at the same scale. Features from layers 2, 3 and 4 go through a 1x1 "adjust" neck
(512/1024/2048 channels to 128/256/512 in `r50_lt`, pysot's `siamrpn_r50_l234_dwxcorr_lt`, or to
256/256/256 in `r50`, pysot's `siamrpn_r50_l234_dwxcorr`). For each level there is a cls and a loc branch: a 3x3
conv on each side (`conv_kernel` on the template, centre 7x7 to a 5x5 kernel; `conv_search` on the
search side, 29x29), a depthwise cross-correlation (search features against the template kernel,
25x25 out), and a two-layer 1x1 head. The three levels are fused with learned softmax weights into
`cls` (2 x 5 anchors) and `loc` (4 x 5 anchors) maps of 25x25. Inputs are raw BGR pixels 0..255,
with no normalization. Both variants have the same structure and the same host code; they differ
in the channel widths, the weights and pysot's tracking defaults (`window_influence` 0.28 / 0.42,
`lr` 0.22 / 0.38 for `r50_lt` / `r50`).

## Dataflow

```
 host (model.py)                                 Metis, 1 core (int8)
 ---------------                                 --------------------
 initialize(): template crop 127x127 --------->  template encoder: ResNet-50 + neck + 6 conv_kernel
                                                     -> 6 kernels (5, 5, C) int8
 dequantize, requantize to the head's   <------
 kernel scale, block layout, 128*sum(k)
 per channel  (kept for the whole target)
 [the template encoder's connection is released; search encoder + head are loaded]

 track(): search crop 255x255 --------------->   search encoder: ResNet-50 + neck + 6 conv_search
          (uint8 -> int8 lookup table)               -> 6 maps (29, 29, C) int8
                                                 xcorr head (same bytes, no host copy):
                                                     6 depthwise 5x5 correlations, 1x1 heads,
                                                     weighted fusion
 softmax score, anchor decode, penalties, <----  cls (25, 25, 64) + loc (25, 25, 64) float32
 cosine window, box update                           (first 10 / 20 channels used)
```

* **Host, per frame**: the search crop (pysot's `get_subwindow`: square crop, parts outside the
  frame filled with the frame's mean colour, `cv2.resize`), int8 quantization through a 256-entry
  lookup table written straight into the padded input buffer, and after the dispatches a
  two-class softmax, the anchor decode and pysot's scoring (scale/aspect penalty `penalty_k`,
  cosine window `window_influence`, size smoothing `lr`). The anchors keep pysot's exact geometry
  (base size stride x stride and its two integer truncations).
* **Metis, per frame**: the search encoder and the cross-correlation head (times per variant in
  the README).
  The encoder's int8 NHWC outputs have the same bytes as the head's blocked `(H, W, C/64, 64)`
  inputs, so they are handed over as views.
* **Template kernels**: dequantized from the template encoder's int8 outputs and requantized
  with the kernel scale the head expects (`head_params.json`). The search features are post-ReLU
  int8 with zero point -128, so `xcorr(q + 128, k) = xcorr(q, k) + 128 * sum(k)`; the second term
  is one constant per channel, computed once per target and passed to the head as an input.
* **One core for three models**: the template encoder's constants fill the whole L2 memory of
  the core. `initialize()` therefore loads it on a connection of its own, runs it, releases the
  connection, and loads the search encoder and head on a new one (about half a second per target).

## Tracking loop

Scoring follows pysot. If the best score is below `conf_low` (0.8) the box is held where it was
and the frame is reported as `LOW CONF`. With `redetect` on, such a frame also marks the target as
lost: the next frames search four 255x255 crops at the frame's own scale (no resizing), on a 2x2
grid offset by 96 px from the last position, decode the crop whose score map peaks highest, and
nearly switch off the cosine window. The target counts as found again once the score exceeds
`conf_high` (0.985). The four crops run one after another on the same core.

Tracking is strictly sequential, so every box belongs to the frame it is drawn on.

## Artifact layout

```
compiled_artifacts/siamrpn_pp_r50_lt_c1/      (and siamrpn_pp_r50_c1/, the same layout)
  template_encoder/    model.json, kernel_function.elf/.c, pool_*_const.bin   (127x127 -> 6 x (5,5,C))
  search_encoder/      model.json, kernel_function.elf/.c, pool_*_const.bin   (255x255 -> 6 x (29,29,C))
  xcorr_head/          model.json, ai_core_kernel_0.elf/.c, l2_constant.bin   (6 maps + 6 kernels -> cls, loc)
  head_params.json     the head's kernel scales and zero-point correction scales, per branch
  LICENSE              pysot (Apache 2.0)
  SHA256SUMS
```

The `.c` files are read when the models are loaded. `model.py` needs only `axelera-rt`, NumPy and
OpenCV (`pipeline.py` also uses Pillow for `--gif`).
