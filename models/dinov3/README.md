# DINOv3 image features

<img src="assets/demo.png" width="100%" alt="DINOv3 ViT-B/16 int8 on the Axelera Edge 130p: a fruit market stall in the middle, surrounded by eight maps of how similar each patch is to one marked patch">
*DINOv3 ViT-B/16, int8 on the 4 AIPU cores of an Axelera Edge 130p. Each map shows how similar every patch is to the patch marked with a
red cross (yellow: most similar). The bananas find the other bananas, a fig the other figs, a melon the other melons,
without any labels. Photo from the [DINOv3 README](https://github.com/facebookresearch/dinov3).*

**Built with DINOv3.**

## Task

General-purpose image features: one RGB image in, DINOv3's embeddings out. There is no head and no
task-specific training. You use the features directly for retrieval, similarity, clustering, or as the input to
your own light head (linear probe, segmentation, depth).

[DINOv3](https://arxiv.org/abs/2508.10104) ([facebookresearch/dinov3](https://github.com/facebookresearch/dinov3))
is a self-supervised Vision Transformer from Meta. It works on 16x16-pixel patches with 2D rotary position
embeddings, and adds a CLS token and 4 register tokens. Two distilled sizes are supported, in the timm release:

| Variant | Backbone | Weights | Use it for |
|---|---|---|---|
| small | ViT-S/16, 384 wide, 6 heads | [`timm/vit_small_patch16_dinov3.lvd1689m`](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m) | speed |
| base | ViT-B/16, 768 wide, 12 heads | [`timm/vit_base_patch16_dinov3.lvd1689m`](https://huggingface.co/timm/vit_base_patch16_dinov3.lvd1689m) | richer features (default) |

Each variant comes at two input sizes: 224x224 (14x14 patches) and 512x512 (32x32 patches, finer dense features).

* **Input**: an RGB image of any size, resized to the square model input. Other aspect ratios are stretched;
  crop first if you need to keep the aspect ratio.
* **Output**, float32 and already LayerNormed (D = 384 for small, 768 for base):
  * `cls`: the (D,) image embedding;
  * `cls_l2norm`: the same at unit length, ready for cosine similarity;
  * `registers`: the 4 register tokens, (4, D);
  * `patch_tokens`: one feature per patch, (14, 14, D) at 224 or (32, 32, D) at 512.
* **On Metis**: the whole network, int8, in one dispatch per image: the patch embedding, all 12 transformer
  blocks and the final LayerNorm. There is a multi-core build and a 1-core build. The multi-core build uses
  4 cores, except small at 224, which uses 3: its 6 attention heads split evenly as 2 per core, and a fourth
  core makes it no faster.
* **On the host**: the resize, one lookup table per channel (mean/std normalization and int8 quantization in
  one step), cutting the image into patches, and splitting the output into tokens. See
  [IMPLEMENTATION.md](IMPLEMENTATION.md).

## Install

You need an Axelera Edge 130p with the `metis-dkms` driver installed (see the Voyager SDK
[install guide](https://github.com/axelera-ai-hub/voyager-sdk/blob/v1.9.0/docs/user-guides/sdk-install.md)).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # axelera-rt 1.9.0, NumPy, Pillow, OpenCV
./scripts/fetch_artifacts.sh
```

`fetch_artifacts.sh` downloads the eight compiled models (413 MB, 545 MB unpacked) into `compiled_artifacts/`: small and base,
224 and 512, each as a multi-core and a 1-core build. It reads from
`$AXELERATE_URL` (default `https://media.axelera.ai/artifacts/experimental/axelerate/v2`) and needs `curl`. No sample video is included: bring your own clip.

## Quick start

Patch features of your own video, written beside the input:

```bash
python pipeline.py --video my_clip.mp4 --out features.mp4                          # base, 512x512
python pipeline.py --variant small --size 224 --video my_clip.mp4 --out features.mp4
```

A camera (needs a display):

```bash
python pipeline.py --camera 0 --show
```

From Python, a similarity map like the ones in the figure above:

```python
import numpy as np
from PIL import Image
import model

dino = model.load_model("base", 512)                 # ViT-B/16 at 512x512; cores=1 for the 1-core build
out = dino.embed(np.asarray(Image.open("market.jpg").convert("RGB")))
patches = out["patch_tokens"]                        # (32, 32, 768), computed on Metis
patches = patches / np.linalg.norm(patches, axis=-1, keepdims=True)

query = patches[12, 9]                               # the patch you point at (row, column)
similarity = patches @ query                         # 32x32 map, 1.0 = same thing
dino.release()
```

Plot `similarity` as a heat map. For a finer map like the figure, run overlapping 512x512 tiles over a larger
image and blend their patch grids. From the same outputs you can build:

* **Image search**: compare `cls_l2norm` of two images with a dot product.
* **Segmentation without labels**: run k-means on `patch_tokens`.
* **A new classifier**: train one linear layer on `cls`.

Up to four 1-core models can share one card, each in its own process or as separate instances. That is the
fastest way to embed many images when per-image latency matters less than throughput. The base model at 512 is
the exception: its 1-core build takes 2 of the card's 4 slots.

## Performance

Host: Intel Core i5-12500, 16 GB, Ubuntu 22.04. Card: Axelera Edge 130p. Voyager SDK 1.9.0. All numbers are from
`benchmark.py --all` on the first 100 frames (1280x720) of a drive down a city street, decoded into memory first,
with one image at a time. The model input is a fixed square, so the numbers do not depend on the video's content.

The multi-core builds split each image across the AIPU cores (model sharding), so every image uses all of its
cores and the next image starts when the previous one is done. FPS is therefore the single-image latency turned
into images per second (1000 / mean latency in ms), not a pipelined throughput. ViT-S/16 at 224x224 uses 3 cores
instead of 4: its 6 attention heads split evenly as 2 per core, and a fourth core makes it no faster, so that
build leaves it free.

| Model | Input | AIPU cores | Metis latency (ms) | Metis FPS | End-to-end latency (ms) | End-to-end FPS |
|---|---|---|---|---|---|---|
| DINOv3 ViT-S/16 | 224x224 | 3 | 11.27 | 88.8 | 17.51 | 57.1 |
| DINOv3 ViT-S/16 | 224x224 | 1 | 14.63 | 68.3 | 25.24 | 39.6 |
| DINOv3 ViT-S/16 | 512x512 | 4 | 39.68 | 25.2 | 57.32 | 17.4 |
| DINOv3 ViT-S/16 | 512x512 | 1 | 78.19 | 12.8 | 93.96 | 10.6 |
| DINOv3 ViT-B/16 | 224x224 | 4 | 19.95 | 50.1 | 31.64 | 31.6 |
| DINOv3 ViT-B/16 | 224x224 | 1 | 29.12 | 34.4 | 43.95 | 22.8 |
| DINOv3 ViT-B/16 | 512x512 | 4 | 64.79 | 15.4 | 83.87 | 11.9 |
| DINOv3 ViT-B/16 | 512x512 | 1 | 155.32 | 6.4 | 164.97 | 6.1 |

* **Metis**: one call of the compiled model, which is the whole network, with the input already prepared: the
  time on Metis plus the PCIe transfer and runtime call.
* **End-to-end**: a decoded 1280x720 frame in memory to its features. This adds the host-side resize, the int8
  lookup and patch cut, and splitting the output into tokens.

Latencies are means: Metis over 200 dispatches of one prepared frame (after 10 warm-up dispatches), end-to-end
over the 100 frames; `benchmark_results.json` also has the p95. The port is not yet fully optimised, so these
numbers are a starting point rather than a ceiling.

```bash
python benchmark.py --video my_clip.mp4 --all      # prints this table, writes benchmark_results.json
```

## How it works

[IMPLEMENTATION.md](IMPLEMENTATION.md) covers the host/device split and the artifact layout.

## License

The provided pre-compiled DINOv3 models are distributed under the
[DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/), kept here as
[LICENSE](LICENSE).
