# DINOv3: implementation notes

How the feature model is split between the host and the Metis AIPU.

## Model in one paragraph

DINOv3 ([paper](https://arxiv.org/abs/2508.10104), [code](https://github.com/facebookresearch/dinov3)) is a
self-supervised Vision Transformer. It cuts the image into 16x16 patches, embeds each one, and adds a class
(CLS) token and 4 register tokens: 201 tokens at 224x224 (14x14 patches), 1029 at 512x512 (32x32). The tokens go
through 12 transformer blocks. Each block has a LayerNorm, attention with 2D rotary position embeddings (RoPE)
on queries and keys, a LayerScale residual, a LayerNorm, a GELU MLP and a second LayerScale residual. A final
LayerNorm follows the blocks. Both variants share this structure. ViT-S/16 is 384 wide with 6 heads; ViT-B/16
is 768 wide with 12 heads. The output is the features themselves: the CLS token as the image embedding, and one
feature vector per patch for dense tasks.

## Dataflow

```
 host (model.py)                                   Metis (one dispatch, graph "encode")
 ---------------                                   ------------------------------------
 frame -> resize to a square (512x512 or 224x224,
 Pillow bicubic, whole frame, no crop)
 per-channel lookup table: mean/std normalize +
 int8 quantize in one step; cut into 16x16
 patches of 3x16x16 = 768 values  -------------->  pixels     (1, g*g, 12, 64) int8
 RoPE table, constant per size (consts.npz) ---->  rope_trig  (1, T, 2*D/64, 64) fp16
 padding mask, constant per size (consts.npz) -->  attn_mask  (1, 1, T, T/64, 64) int8
                                                   patch embedding (a matmul), CLS + registers
                                                   12 x transformer block with 2D RoPE
                                                   final LayerNorm
 drop the padding rows, split into CLS,   <------  output     (1, T, D/64, 64) fp16
 4 registers and the g x g patch features
```

g is the patch grid (14 or 32). T is the token count padded to a multiple of 64: 256 at 224, 1088 at 512. D is
the width (384 or 768). The padded token positions are masked out of attention by `attn_mask`, so the real
tokens see exactly the unpadded sequence.

* **Host, before the device.** The whole frame is resized to a square with Pillow's antialiased bicubic
  filter; other aspect ratios are stretched. A 256-entry table per channel then maps each uint8 pixel straight
  to its int8 device value: mean/std normalization, the input scale, rounding and clamping in one lookup. The
  patch embedding runs on Metis as a matmul, so the host cuts the image into 16x16 patches and flattens each in
  (channel, row, column) order. 3x16x16 = 768 values is exactly 12 words of 64, so no padding is needed.
  For a 1280x720 frame this takes about 5 ms at 224 and 9 ms at 512 with the CPU at full clock, most of it the
  resize (see the README's Performance section for the per-frame totals).
* **Metis.** The whole network in one dispatch, int8 weights and activations, fp16 output.
* **Host, after the device.** The output rows past the real token count are dropped. Row 0 is the CLS token,
  rows 1-4 the registers, and the rest the patch features in row-major patch order. The output is already
  LayerNormed.
* **Visualisation** (`pipeline.py`, not part of the model). The patch features are projected onto their
  three main principal components, fitted on the first 10 frames and then fixed. Each component is stretched
  between its 1st and 99th percentile and shown as red, green and blue, then resized to the frame.

## What runs on Metis

| Stage | What | Calls per frame |
|---|---|---|
| embed | patch embedding matmul, CLS and register tokens | 1 |
| block | LayerNorm, q/k/v projections, RoPE on q and k, attention, output projection, LayerScale residual, LayerNorm, GELU MLP, LayerScale residual | 12 |
| final norm | LayerNorm of every token | 1 |

All of it is one graph, one dispatch, with the activations kept on the card between stages.

* **Multi-core builds** (4 cores; ViT-S/16 at 224 uses 3) split each block across the cores:
  - the q, k and v projections run one per core in parallel;
  - the attention heads are divided between the cores;
  - the MLP's first layer is split by output columns and its second layer by token rows.
* **Linear layers** use a fused matmul kernel. Each core loads a layer's weights into the matrix unit once,
  then streams the token rows through it in bands, with the next band's transfer overlapping the current band's
  compute.
* **Attention at 512.** The 512 builds keep each attention probability as two int8 digits (a high and a low
  part), and the attention-times-values product runs once per digit. With 1029 tokens most attention weights
  are small, and a single int8 digit would round them to zero. The 224 builds use one digit.
* **1-core builds** run the same graph on one core. Four 1-core models can share a card, one process or
  instance per core. The exception is the ViT-B/16 512 1-core build: it reserves 2 of the card's 4
  sub-devices, because its shared L2 buffers (9.0 MB) exceed one core's share.

## Artifact layout

`scripts/fetch_artifacts.sh` fills `compiled_artifacts/`:

```
compiled_artifacts/
├── dinov3_small_224_c3/   ViT-S/16, 224x224, 3 cores          28 MB
├── dinov3_small_224_c1/   ViT-S/16, 224x224, 1 core           27 MB
├── dinov3_small_512_c4/   ViT-S/16, 512x512, 4 cores          32 MB
├── dinov3_small_512_c1/   ViT-S/16, 512x512, 1 core           31 MB
├── dinov3_base_224_c4/    ViT-B/16, 224x224, 4 cores         104 MB
├── dinov3_base_224_c1/    ViT-B/16, 224x224, 1 core          104 MB
├── dinov3_base_512_c4/    ViT-B/16, 512x512, 4 cores         110 MB
└── dinov3_base_512_c1/    ViT-B/16, 512x512, 1 core          110 MB (reserves 2 sub-devices)
```

Each build holds:

* `model.json`: the device graph `encode`, its inputs and outputs, and its memory pools.
* `dinov3_vit{s,b}16_full.elf` and its generated `.c`: the kernels.
* `bin/`: per-stage constants.
* `outlined_weights__graph_input/`: the int8 weights and their per-channel scales, 307 blobs.
* `consts.npz`: the `rope_trig` and `attn_mask` inputs for that input size.
* `meta.json`: backbone, input size, cores, sub-devices, token counts and the int8 input scale `pixel_scale`.
* `LICENSE`: the DINOv3 License, which must travel with the weights.

## Runtime dependencies

`axelera-rt` (the Voyager SDK runtime) to load `model.json` and dispatch. NumPy and Pillow in `model.py`.
OpenCV in `pipeline.py` and `benchmark.py` for video decode, drawing and writing.
