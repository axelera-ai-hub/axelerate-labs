# ViTPose-B: implementation notes

How the pose model is split between the host and the Metis AIPU.

## Model in one paragraph

ViTPose ([paper](https://arxiv.org/abs/2204.12484), [code](https://github.com/ViTAE-Transformer/ViTPose))
is top-down: each person is cut out of the frame with an affine crop (the box grown to a 3:4 aspect
ratio and padded 1.25x) onto a 256x192 input, which a plain ViT-B/16 turns into 16x12 = 192 patch
tokens of width 768, through 12 transformer blocks and a final LayerNorm. The "simple" head applies
a ReLU, upsamples the token grid 4x to 64x48 and runs a 3x3 convolution to 17 heatmaps, one per
keypoint. Each keypoint is the heatmap peak, refined to sub-pixel precision (DARK) and mapped back
through the inverse of the crop.

## Dataflow

```
 host (model.py)                                      Metis, 4 cores (one dispatch, graph "main")
 ---------------                                      -------------------------------------------
 frame + person box -> affine crop to 256x192,
 mean/std normalize -> patch embedding (im2col +
 one matmul) + position embedding  --------------->  tokens (1, 192, 12, 64) fp16
                                                     12 x ViT block (LayerNorm, q/k/v, attention,
                                                         out proj, LayerNorm, GELU MLP)
                                                     final LayerNorm
 head: ReLU, 768 -> 17x9 tap projection,  <-------  tokens (1, 192, 12, 64) fp16
 bilinear 4x, 3x3 shift-sum -> 17 heatmaps 64x48
 -> argmax, DARK refinement, inverse crop -> 17 keypoints
```

* **Host, before the device** (about 2 ms): the affine crop (`cv2.warpAffine`), mean/std
  normalization, and the patch embedding. The embedding is a 16x16 stride-16 convolution with
  padding 2; on a 256x192 input it only ever reads the top and left padding, so it is a 2-pixel
  shift, an im2col and one 768x768 matmul. The position embedding is added in the same step.
* **Metis** (about 13 ms including PCIe): the 12 transformer blocks and the final LayerNorm, int8
  weights, on 4 AI cores, in one dispatch.
* **Host, after the device** (about 2 ms): the simple head, rewritten exactly. Bilinear upsampling
  and zero-padded shifts act on each channel separately, so they commute with the 3x3 conv's
  channel mix: the 768 -> 17x9 projection runs at 16x12, and only the 153 tap maps are upsampled
  4x and shift-summed into 17 heatmaps. Then the keypoint decode.
* **Person boxes**: `pipeline.py` gets them from RT-DETR R50 on the host CPU (PyTorch +
  transformers). The detector is a demo convenience, not part of the model, and dominates the
  frame time.
* People are posed one after another at batch 1.

## Artifact layout

```
compiled_artifacts/vitpose_b_c4/
  graph/model.json        device graph "main": input tokens (1, 192, 12, 64) fp16, output the same shape
  graph/*.elf, outlined weights   kernels and int8 weights referenced by model.json
  host_params.npz         patch embedding weight/bias, position embedding, head taps and bias
  meta.json               input size, grid, hidden size, core count
```

`model.py` needs only `axelera-rt`, NumPy and OpenCV; the detector in `pipeline.py` adds PyTorch
and transformers.
