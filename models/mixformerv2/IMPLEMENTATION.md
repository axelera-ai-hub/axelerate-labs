# MixFormerV2: implementation notes

How the tracker is split between the host and the Metis AIPU.

The tracker runs on **one AIPU core**. Each frame's search crop is centred on the previous
frame's prediction, so frame N cannot start before frame N-1 is finished, and there is nothing to
spread over more cores.

## Model in one paragraph

MixFormerV2 ([paper](https://arxiv.org/abs/2305.15896), [code](https://github.com/MCG-NJU/MixFormerV2))
is a one-stream tracker: a template crop (twice the target size), an "online" template crop and a
search crop (4.5 times the target size) are cut into 16x16 patches and processed together by one
plain ViT, with four learned regression tokens appended to the sequence. Attention is asymmetric:
template tokens attend only to template tokens, while search and regression tokens attend to
everything. After the last block, a small MLP head turns each regression token into a
distribution over 96 coordinate bins, and the expectation of that distribution is one box edge
(left, right, top, bottom). There is no anchor, no NMS and no score map.

| | small | base |
|---|---|---|
| Blocks | 4 | 8 |
| Width / heads / MLP | 768 / 12 / 768 | 768 / 12 / 3072 |
| Template / search crop | 112 / 224 px | 128 / 288 px |
| Tokens (real / on device) | 298 / 320 | 456 / 512 |

This port never refreshes the online template (online == template for the whole sequence), so the
score head that upstream uses to decide refreshes is not used.

## Dataflow

```
 host (model.py)                                   Metis, 1 core (one dispatch, graph "track")
 ---------------                                   -----------------------------------
 frame -> crop template (once) and search           pixels (1, P, 12, 64) int8 ----+
          resize, normalize, int8 quantize,         attn_mask (1,1,S,S/64,64) int8 -+
          im2col into 16x16 patches  ------------>  embed: patch matmul + bias, append
                                                        4 regression tokens, + pos. embedding
                                                    N x ViT block (LayerNorm, q/k/v, masked
                                                        SDPA, out proj, LayerNorm, GELU MLP)
                                                    box head on the 4 regression rows:
                                                        Linear -> LayerNorm -> ReLU -> Linear
 box head tail: LayerNorm(96), softmax,  <-------  logits (4, 128) fp32 (96 bins + padding)
 soft-argmax -> [l, r, t, b] -> frame box
```

P is the number of patches (2 x template + search), S the device sequence length.

* **Host, per frame**: search crop with `cv2.resize`, mean/std normalization and int8
  quantization folded into one multiply-add per channel, im2col. The template's patch columns are
  quantized once at `initialize()` and reused. After the dispatch: one LayerNorm over 96 values,
  a softmax and a weighted sum per regression token, in float64 numpy.
* **Metis**: everything else. The graph is authored as three kernel kinds that run back to back
  inside one dispatch: `embed`, `block` (compiled once and invoked N times with each layer's own
  weights) and `box_head`. The residual stream between kernels stays in device DDR as fp16.
* The attention mask is a constant computed on the host from the token layout and passed as an
  input; padded key columns (tokens S_real..S) are masked as well. A masked score gets the int8
  value -127, which the device softmax treats as exp() = 0.

The last LayerNorm and the softmax over the coordinate bins stay on the host on purpose: the box
edge is an expectation over a peaked 96-bin distribution, which is sensitive to the softmax's
exp/reciprocal approximations; on the host they cost a few microseconds.

## Artifact layout

```
compiled_artifacts/mixformerv2_<variant>_c1/
  model.json             device graph "track": inputs pixels + attn_mask, output box logits
  meta.json              model config, cores, pixel scale, input shapes, host LayerNorm params
  *.elf, outlined_weights__graph_input/, ...   kernels and int8 weights referenced by model.json
```

`model.py` needs only `axelera-rt`, NumPy and OpenCV.
