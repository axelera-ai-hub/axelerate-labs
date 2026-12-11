"""MixFormerV2 single-object tracker, int8 on one Metis AIPU core.

The tracker crops a template around the first-frame box and, every following frame, a search
region around the previous prediction. Both crops go through one ViT (MixFormerV2's one-stream
backbone with four regression tokens) and a small box head that turns each regression token into
one box edge.

    Tracker            initialize(frame, box) / track(frame) -> box
    MetisBackbone      the compiled int8 model: one device dispatch per frame, then a host tail

Each frame's search crop is centred on the previous frame's prediction, so frames are processed
one at a time, on a single AIPU core.

What runs where: the host crops, normalizes and int8-quantizes the pixels
(im2col into 16x16 patches); Metis runs patch embedding, every transformer block and the first
three box-head stages (Linear, LayerNorm, ReLU, Linear) in one dispatch; the host finishes with the
box head's last LayerNorm, a softmax over 96 coordinate bins and the soft-argmax. See
IMPLEMENTATION.md.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_ARTIFACT = HERE / "compiled_artifacts" / "mixformerv2_{variant}_c1"
VARIANTS = ("small", "base")

TEMPLATE_FACTOR = 2.0  # template crop side = 2.0 * sqrt(w*h) of the target box
SEARCH_FACTOR = 4.5  # search crop side = 4.5 * sqrt(w*h) of the previous prediction
PIXEL_MEAN = np.array([0.485, 0.456, 0.406], np.float32)  # RGB mean/std the checkpoints were trained with
PIXEL_STD = np.array([0.229, 0.224, 0.225], np.float32)
MASK_NEG = -127  # int8 attention-mask value for a key a query may not see


def default_artifact(variant: str) -> Path:
    return Path(str(DEFAULT_ARTIFACT).format(variant=variant))


# ---------------------------------------------------------------------------------------------
# Configuration: everything is derived from tensor shapes, so --variant only selects files.


@dataclass
class MixFormerConfig:
    hidden_size: int = 768
    num_heads: int = 12
    depth: int = 4
    intermediate_size: int = 768
    layernorm_eps: float = 1e-6
    patch_size: int = 16
    num_channels: int = 3
    template_size: int = 112
    search_size: int = 224
    num_reg_tokens: int = 4
    feat_sz: int = 96  # box-head coordinate bins

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def patches_t(self) -> int:
        return (self.template_size // self.patch_size) ** 2

    @property
    def patches_s(self) -> int:
        return (self.search_size // self.patch_size) ** 2

    @property
    def num_patches(self) -> int:
        return 2 * self.patches_t + self.patches_s  # template, online template, search

    @property
    def num_template_tokens(self) -> int:
        return 2 * self.patches_t

    @property
    def seq_real(self) -> int:
        return self.num_patches + self.num_reg_tokens

    @property
    def seq_pad(self) -> int:
        return -(-self.seq_real // 64) * 64  # device sequence length (multiple of 64)

    @property
    def patch_dim(self) -> int:
        return self.num_channels * self.patch_size**2

    @property
    def head_stride(self) -> float:
        return self.search_size / self.feat_sz


def attention_allowed(config: MixFormerConfig, seq: int) -> np.ndarray:
    """MixFormerV2's asymmetric mixed attention, as a (seq, seq) boolean matrix.

    Template queries see only the two template crops, so the template representation never depends
    on the search region. Search and regression-token queries see every real token. Padded query
    rows (seq > seq_real) see the real tokens too, which keeps their softmax well defined; their
    outputs are never read.
    """
    allowed = np.zeros((seq, seq), dtype=bool)
    t = config.num_template_tokens
    allowed[:t, :t] = True
    allowed[t:, : config.seq_real] = True
    return allowed


# ---------------------------------------------------------------------------------------------
# Crops and box bookkeeping.
#
# Frames stay in OpenCV's BGR order and are normalized with RGB mean/std statistics anyway. The
# released checkpoints were trained with this pipeline (upstream reads frames with OpenCV), so the
# channel order is kept as is.


def sample_target(frame, box, area_factor: float, output_sz: int):
    """Square crop centred on box=[x, y, w, h] with side area_factor*sqrt(w*h), zero-padded where
    it leaves the frame, resized to output_sz. Returns (crop, resize_factor)."""
    x, y, w, h = (float(v) for v in box)
    crop_sz = math.ceil(math.sqrt(w * h) * area_factor)
    if crop_sz < 1:
        raise ValueError(f"degenerate target box {box}")
    x1 = int(round(x + 0.5 * w - crop_sz * 0.5))
    y1 = int(round(y + 0.5 * h - crop_sz * 0.5))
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


def map_box_back(box_cxcywh, state, resize_factor: float, search_size: int):
    """Normalized cxcywh in search-crop coordinates -> [x, y, w, h] in the frame."""
    cx_prev = state[0] + 0.5 * state[2]
    cy_prev = state[1] + 0.5 * state[3]
    cx, cy, w, h = (float(v) * search_size / resize_factor for v in box_cxcywh)
    half_side = 0.5 * search_size / resize_factor
    cx_real = cx + (cx_prev - half_side)
    cy_real = cy + (cy_prev - half_side)
    return [cx_real - 0.5 * w, cy_real - 0.5 * h, w, h]


def clip_box(box, height: int, width: int, margin: int = 10):
    x1, y1, w, h = box
    x2, y2 = x1 + w, y1 + h
    x1 = min(max(0, x1), width - margin)
    x2 = min(max(margin, x2), width)
    y1 = min(max(0, y1), height - margin)
    y2 = min(max(margin, y2), height)
    return [x1, y1, max(margin, x2 - x1), max(margin, y2 - y1)]


def box_iou_xywh(a, b) -> float:
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = max(0.0, a[2]) * max(0.0, a[3]) + max(0.0, b[2]) * max(0.0, b[3]) - inter
    return inter / union if union > 0 else 0.0


def decode_box_logits(logits: np.ndarray, ln_w, ln_b, eps: float, config: MixFormerConfig):
    """Box-head tail: (4, feat_sz) pre-LayerNorm logits for tokens [l, r, t, b] -> normalized
    cxcywh. LayerNorm, softmax over the coordinate bins, soft-argmax."""
    x = logits.astype(np.float64)
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    x = (x - mu) / np.sqrt(var + eps) * ln_w + ln_b
    x = np.exp(x - x.max(-1, keepdims=True))
    p = x / x.sum(-1, keepdims=True)
    coord = (p * (np.arange(config.feat_sz) * config.head_stride)).sum(-1) / config.search_size
    l, r, t, b = coord  # token order is [l, r, t, b]
    return np.array([(l + r) / 2, (t + b) / 2, r - l, b - t])


# ---------------------------------------------------------------------------------------------
# int8 on Metis via axelera.runtime. The artifact directory is what scripts/fetch_artifacts.sh downloads:
# model.json (the device graph "track"), meta.json (shapes, pixel scale, the host tail's
# LayerNorm parameters) and the kernel/weight files model.json references.


_NP_DTYPE = {"int8": np.int8, "int16": np.int16, "int32": np.int32, "float16": np.float16, "float32": np.float32}


class MetisBackbone:
    """The compiled int8 model. One `_run_graph("track")` dispatch per frame."""

    def __init__(self, artifact_dir) -> None:
        artifact_dir = Path(artifact_dir)
        if not (artifact_dir / "model.json").exists():
            raise FileNotFoundError(
                f"{artifact_dir}/model.json not found: run scripts/fetch_artifacts.sh"
            )
        meta = json.loads((artifact_dir / "meta.json").read_text())
        self.meta = meta
        self.config = MixFormerConfig(**meta["config"])
        cfg = self.config
        if int(meta["cores"]) != 1:
            raise ValueError(f"{artifact_dir} is built for {meta['cores']} cores; the tracker runs on one core")
        self.graph = meta.get("graph", "track")
        spec = json.loads((artifact_dir / "model.json").read_text())["graphs"][self.graph]
        self._inputs = [(i["name"], tuple(i["shape"]), _NP_DTYPE[i["dtype"]]) for i in spec["inputs"]]
        out = spec["outputs"][0]
        self._out = np.zeros(tuple(out["shape"]), _NP_DTYPE[out["dtype"]])
        self.pixel_scale = float(meta["pixel_scale"])
        self.pixel_shape = tuple(meta["pixel_shape"])  # (1, num_patches, k_blocks, 64)
        self._mask = self._make_mask(tuple(meta["mask_shape"]))
        self._ln = (np.asarray(meta["head_ln"]["weight"]), np.asarray(meta["head_ln"]["bias"]), meta["head_ln"]["eps"])
        # Fold the mean/std normalization and the int8 pixel scale into one affine map per channel.
        self._pix_mul = (1.0 / (255.0 * PIXEL_STD * self.pixel_scale)).astype(np.float32)
        self._pix_add = (-PIXEL_MEAN / (PIXEL_STD * self.pixel_scale)).astype(np.float32)
        self._pixels = np.zeros(self.pixel_shape, np.int8)
        self._pixels_flat = self._pixels.reshape(cfg.num_patches, -1)
        from axelera.runtime import Context

        self.ctx = Context()
        devices = self.ctx.list_devices()
        if not devices:
            raise RuntimeError("no Metis device found (is the metis driver loaded?)")
        self.connection = self.ctx.device_connect(device=devices[0], num_sub_devices=1)
        self._model = self.ctx.load_model(str(artifact_dir / "model.json"))
        self.instance = self.connection.load_model_instance(self._model)

    def _make_mask(self, shape) -> np.ndarray:
        seq = shape[2]
        mask = np.where(attention_allowed(self.config, seq), 0, MASK_NEG).astype(np.int8)
        return mask.reshape(shape).copy()

    def quantize_crop(self, crop_hwc: np.ndarray) -> np.ndarray:
        """uint8 BGR crop -> int8 patch columns (num_patches, C*P*P)."""
        x = crop_hwc.astype(np.float32) * self._pix_mul + self._pix_add
        q = np.clip(np.rint(x), -127, 127).astype(np.int8)
        return patch_columns(q.transpose(2, 0, 1), self.config.patch_size)

    def set_template(self, template_crop: np.ndarray) -> None:
        cfg = self.config
        cols = self.quantize_crop(template_crop)
        k = cols.shape[1]
        self._pixels_flat[: cfg.patches_t, :k] = cols
        self._pixels_flat[cfg.patches_t : 2 * cfg.patches_t, :k] = cols  # online == template

    def run(self, search_crop: np.ndarray) -> np.ndarray:
        """One device dispatch -> (4, feat_sz) pre-LayerNorm box logits."""
        cfg = self.config
        cols = self.quantize_crop(search_crop)
        self._pixels_flat[cfg.num_template_tokens :, : cols.shape[1]] = cols
        named = {"pixels": self._pixels, "attn_mask": self._mask}
        inputs = [named[name] for name, _, _ in self._inputs]
        self.instance._run_graph(graph=self.graph, inputs=inputs, outputs=[self._out])
        return self._out.reshape(cfg.num_reg_tokens, -1)[:, : cfg.feat_sz].astype(np.float32)

    def predict_crop(self, search_crop: np.ndarray) -> np.ndarray:
        return decode_box_logits(self.run(search_crop), *self._ln, self.config)

    def release(self) -> None:
        if self.ctx is not None:
            self.ctx.release()
            self.ctx = None


class Tracker:
    """Single-object tracker.

    initialize(frame, box) once with the first frame and its [x, y, w, h] box, then track(frame)
    for every following frame. The online template is never refreshed (online == template).
    """

    def __init__(self, backbone) -> None:
        self.backbone = backbone
        self.config = backbone.config
        self.state = None

    def initialize(self, frame_bgr, box) -> None:
        crop, _ = sample_target(frame_bgr, box, TEMPLATE_FACTOR, self.config.template_size)
        self.backbone.set_template(crop)
        self.state = [float(v) for v in box]

    def track(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        size = self.config.search_size
        crop, resize_factor = sample_target(frame_bgr, self.state, SEARCH_FACTOR, size)
        box = self.backbone.predict_crop(crop)
        self.state = clip_box(map_box_back(box, self.state, resize_factor, size), h, w)
        return self.state


def load_backbone(variant: str, *, artifact_dir=None) -> MetisBackbone:
    """The compiled single-core model; the path defaults to the gitignored compiled_artifacts/
    folder that scripts/fetch_artifacts.sh fills."""
    return MetisBackbone(artifact_dir or default_artifact(variant))


def config_dict(cfg: MixFormerConfig) -> dict:
    return asdict(cfg)
