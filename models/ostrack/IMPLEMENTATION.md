# OSTrack: implementation notes

How the tracker is split between the host and the Metis AIPU.

The tracker runs on **one AIPU core**. Each frame's search crop is centred on the previous
frame's prediction, so frame N cannot start before frame N-1 is finished, and there is nothing to
spread over more cores.

## Model in one paragraph

OSTrack ([paper](https://arxiv.org/abs/2203.11991), [code](https://github.com/botaoye/OSTrack)) is
a one-stream tracker: a template crop (twice the target size, 128 px) and a search crop (four times
the target size, 256 px) are cut into 16x16 patches and processed together by one ViT-B/16
(12 blocks, width 768, 12 heads). Template and search tokens attend to each other in every block.
After the last block, the 16x16 grid of search tokens goes to the CENTER head: three conv towers
predict a centre score map, a box size map and a sub-cell offset map. The score map is multiplied
by a Hann window that favours small motion, and the box is read at its peak. The template is
never refreshed.

## Dataflow

```
 host (model.py)                                   Metis, 1 core (one dispatch, graph "track")
 ---------------                                   -------------------------------------------
 frame -> BGR to RGB, crop template (once)          pixels (1, 320, 12, 64) int8 ------+
          and search, resize, normalize,            attn_mask (1, 1, 320, 5, 64) int8 -+
          int8 quantize, im2col into     -------->  patch embedding + position embedding
          16x16 patches                             12 x ViT block over the 64 template +
                                                        256 search tokens
                                                    CENTER head on the 16x16 search grid:
                                                        conv towers, sigmoid, Hann window
 argmax of the score map, read size and  <-------  output (1, 16, 16, 3, 64) fp32:
 offset there -> (cx, cy, w, h) -> frame box           score map, size map, offset map
```

* **Host, per frame**: search crop with `cv2.resize`, mean/std normalization and int8
  quantization folded into one multiply-add per channel, im2col. The template's patch columns are
  quantized once at `initialize()` and reused. After the dispatch: one argmax over 256 scores and
  a few lines of coordinate arithmetic to map the box from the search crop back to the frame.
* **Metis**: everything else, including the box head, so no learned weights are left on the host.
* The attention mask is computed on the host from the token layout and passed as an input; padded
  key columns are masked with the int8 value -127, which the device softmax treats as exp() = 0.

## Artifact layout

```
compiled_artifacts/ostrack_256_c1/
  model.json             device graph "track": inputs pixels + attn_mask, output score/size/offset maps
  meta.json              model config, pixel scale, input shapes
  *.elf, outlined_weights__graph_input/, ...   kernels and int8 weights referenced by model.json
```

`model.py` needs only `axelera-rt`, NumPy and OpenCV.
