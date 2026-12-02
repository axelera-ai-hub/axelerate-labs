"""OSTrack single-object tracker, int8 on one Metis AIPU core.

The tracker crops a template around the first-frame box and, every following frame, a search
region around the previous prediction. Both crops go through one ViT-B/16 (OSTrack's joint
template + search token sequence) and the CENTER box head, all in one device dispatch.

    Tracker            initialize(frame, box) / track(frame) -> box
    MetisModel         the compiled int8 model: one device dispatch per frame, then box decode

Each frame's search crop is centred on the previous frame's prediction, so frames are processed
one at a time, on a single AIPU core.

What runs where: the host crops, normalizes and int8-quantizes the pixels (im2col into 16x16
patches); Metis runs the patch embedding, the 12 transformer blocks and the CENTER head (conv
towers, sigmoid, Hann window); the host picks the peak of the response map and maps the box back
to frame pixels. See IMPLEMENTATION.md.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_ARTIFACT = HERE / "compiled_artifacts" / "ostrack_256_c1"

TEMPLATE_FACTOR = 2.0  # template crop side = 2.0 * sqrt(w*h) of the target box
SEARCH_FACTOR = 4.0  # search crop side = 4.0 * sqrt(w*h) of the previous prediction
PIXEL_MEAN = np.array([0.485, 0.456, 0.406], np.float32)  # RGB mean/std the checkpoint was trained with
PIXEL_STD = np.array([0.229, 0.224, 0.225], np.float32)
MASK_NEG = -127  # int8 attention-mask value for a padded key

_NP_DTYPE = {"int8": np.int8, "int16": np.int16, "int32": np.int32, "float16": np.float16, "float32": np.float32}


# ---------------------------------------------------------------------------------------------
# Crops and box bookkeeping


def sample_target(frame, box, area_factor: float, output_sz: int):
    """Square crop centred on box=[x, y, w, h] with side area_factor*sqrt(w*h), zero-padded where
    it leaves the frame, resized to output_sz. Returns (crop, resize_factor)."""
    x, y, w, h = (float(v) for v in box)
    crop_sz = math.ceil(math.sqrt(w * h) * area_factor)
    if crop_sz < 1:
        raise ValueError(f"degenerate target box {box}")
    x1 = round(x + 0.5 * w - crop_sz * 0.5)
    y1 = round(y + 0.5 * h - crop_sz * 0.5)
    x2, y2 = x1 + crop_sz, y1 + crop_sz
    x1_pad, y1_pad = max(0, -x1), max(0, -y1)
    x2_pad = max(x2 - frame.shape[1] + 1, 0)
    y2_pad = max(y2 - frame.shape[0] + 1, 0)
    crop = frame[y1 + y1_pad : y2 - y2_pad, x1 + x1_pad : x2 - x2_pad, :]
    crop = cv2.copyMakeBorder(crop, y1_pad, y2_pad, x1_pad, x2_pad, cv2.BORDER_CONSTANT)
    return cv2.resize(crop, (output_sz, output_sz)), output_sz / crop_sz


def patch_columns(chw: np.ndarray, patch: int) -> np.ndarray:
    """(C, H, W) -> (num_patches, C*P*P) in (c, kh, kw) order: the patch embedding is a
    non-overlapping convolution, so it is exactly a matmul over these columns."""
    c, h, w = chw.shape
    x = chw.reshape(c, h // patch, patch, w // patch, patch).transpose(1, 3, 0, 2, 4)
    return x.reshape((h // patch) * (w // patch), c * patch * patch)


def clip_box(box, height: int, width: int, margin: int = 10):
    x1, y1, w, h = box
    x2, y2 = x1 + w, y1 + h
    x1 = min(max(0, x1), width - margin)
    x2 = min(max(margin, x2), width)
    y1 = min(max(0, y1), height - margin)
    y2 = min(max(margin, y2), height)
    return [x1, y1, max(margin, x2 - x1), max(margin, y2 - y1)]


# ---------------------------------------------------------------------------------------------
# int8 on Metis via axelera.runtime. The artifact directory is what scripts/fetch_artifacts.sh
# downloads: model.json (the device graph "track"), meta.json (shapes, pixel scale) and the
# kernel/weight files model.json references.


class MetisModel:
    """The compiled int8 model (backbone + CENTER head). One `_run_graph("track")` dispatch per frame."""

    def __init__(self, artifact_dir=DEFAULT_ARTIFACT) -> None:
        artifact_dir = Path(artifact_dir)
        if not (artifact_dir / "model.json").exists():
            raise FileNotFoundError(f"{artifact_dir}/model.json not found: run scripts/fetch_artifacts.sh")
        meta = json.loads((artifact_dir / "meta.json").read_text())
        cfg = meta["config"]
        self.patch = cfg["patch_size"]
        self.template_size = cfg["template_size"]
        self.search_size = cfg["search_size"]
        self.feat_sz = self.search_size // self.patch
        self.patches_t = (self.template_size // self.patch) ** 2
        seq_real = self.patches_t + self.feat_sz**2
        spec = json.loads((artifact_dir / "model.json").read_text())["graphs"]["track"]
        self._inputs = [(i["name"], tuple(i["shape"]), _NP_DTYPE[i["dtype"]]) for i in spec["inputs"]]
        out = spec["outputs"][0]
        self._out = np.zeros(tuple(out["shape"]), _NP_DTYPE[out["dtype"]])

        pixel_scale = float(meta["pixel_scale"])
        pixel_shape = tuple(meta["pixel_shape"])  # (1, num_patches, k_blocks, 64)
        mask_shape = tuple(meta["mask_shape"])
        keys = np.arange(mask_shape[-2] * 64).reshape(mask_shape[-2], 64)
        self._mask = np.broadcast_to(np.where(keys < seq_real, 0, MASK_NEG).astype(np.int8), mask_shape).copy()
        # Fold the mean/std normalization and the int8 pixel scale into one affine map per channel.
        self._pix_mul = (1.0 / (255.0 * PIXEL_STD * pixel_scale)).astype(np.float32)
        self._pix_add = (-PIXEL_MEAN / (PIXEL_STD * pixel_scale)).astype(np.float32)
        self._pixels = np.zeros(pixel_shape, np.int8)
        self._pixels_flat = self._pixels.reshape(pixel_shape[1], -1)

        from axelera.runtime import Context

        self.ctx = Context()
        devices = self.ctx.list_devices()
        if not devices:
            raise RuntimeError("no Metis device found (is the metis driver loaded?)")
        self.connection = self.ctx.device_connect(device=devices[0], num_sub_devices=1)
        self._model = self.ctx.load_model(str(artifact_dir / "model.json"))
        self.instance = self.connection.load_model_instance(self._model)

    def quantize_crop(self, crop_rgb: np.ndarray) -> np.ndarray:
        """uint8 RGB crop -> int8 patch columns (num_patches, C*P*P)."""
        x = crop_rgb.astype(np.float32) * self._pix_mul + self._pix_add
        q = np.clip(np.rint(x), -127, 127).astype(np.int8)
        return patch_columns(q.transpose(2, 0, 1), self.patch)

    def set_template(self, template_crop: np.ndarray) -> None:
        cols = self.quantize_crop(template_crop)
        self._pixels_flat[: self.patches_t, : cols.shape[1]] = cols

    def dispatch(self) -> None:
        named = {"pixels": self._pixels, "attn_mask": self._mask}
        self.instance._run_graph(graph="track", inputs=[named[n] for n, _, _ in self._inputs], outputs=[self._out])

    def predict_crop(self, search_crop: np.ndarray) -> np.ndarray:
        """Search crop -> (cx, cy, w, h), normalized to the search crop."""
        cols = self.quantize_crop(search_crop)
        self._pixels_flat[self.patches_t :, : cols.shape[1]] = cols
        self.dispatch()
        # (1, feat, feat, 3, 64): block 0 lane 0 = Hann-windowed centre response,
        # block 1 lanes 0-1 = size (w, h), block 2 lanes 0-1 = offset (x, y)
        out = self._out.reshape(self.feat_sz, self.feat_sz, 3, 64)
        idx = int(np.argmax(out[..., 0, 0]))
        iy, ix = divmod(idx, self.feat_sz)
        w, h = out[iy, ix, 1, :2]
        ox, oy = out[iy, ix, 2, :2]
        return np.array([(ix + ox) / self.feat_sz, (iy + oy) / self.feat_sz, w, h], np.float64)

    def release(self) -> None:
        if self.ctx is not None:
            self.ctx.release()
            self.ctx = None


class Tracker:
    """Single-object tracker.

    initialize(frame, box) once with the first frame (BGR) and its [x, y, w, h] box, then
    track(frame) for every following frame. The template is never refreshed.
    """

    def __init__(self, model: MetisModel) -> None:
        self.model = model
        self.state = None

    def initialize(self, frame_bgr, box) -> None:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        crop, _ = sample_target(rgb, box, TEMPLATE_FACTOR, self.model.template_size)
        self.model.set_template(crop)
        self.state = [float(v) for v in box]

    def track(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        size = self.model.search_size
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        crop, resize_factor = sample_target(rgb, self.state, SEARCH_FACTOR, size)
        cx, cy, bw, bh = self.model.predict_crop(crop) * size / resize_factor
        half = 0.5 * size / resize_factor
        cx += self.state[0] + 0.5 * self.state[2] - half
        cy += self.state[1] + 0.5 * self.state[3] - half
        self.state = clip_box([cx - 0.5 * bw, cy - 0.5 * bh, bw, bh], h, w)
        return self.state


def load_model(artifact_dir=None) -> MetisModel:
    """The compiled single-core model; the path defaults to the gitignored compiled_artifacts/
    folder that scripts/fetch_artifacts.sh fills."""
    return MetisModel(artifact_dir or DEFAULT_ARTIFACT)
