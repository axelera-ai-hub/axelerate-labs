"""SiamRPN++ (ResNet-50) single-object tracker, the whole network int8 on Metis.

Two pysot checkpoints (`variant`): `r50_lt` (siamrpn_r50_l234_dwxcorr_lt, the default) and `r50`
(siamrpn_r50_l234_dwxcorr). Each is three compiled models, all on one AIPU core:

  template encoder   127x127 template crop -> six 5x5 correlation kernels   (once per target)
  search encoder     255x255 search crop   -> six 29x29 feature maps        (every frame)
  xcorr head         depthwise cross-correlation + RPN heads -> cls, loc     (every frame)

The host crops, quantizes the crop to int8 with a lookup table, and decodes the anchors.

Each frame's search crop is centred on the previous frame's result, so frame N cannot start before
frame N-1 is done: the tracker runs one frame at a time on a single AIPU core. With
`TrackerConfig(redetect=True)` a lost target is searched for in a 2x2 grid of crops around its last
position, one crop after another on the same core. See IMPLEMENTATION.md.

    import model
    tracker = model.Tracker(model.load_model())          # load_model("r50") for the other checkpoint
    tracker.initialize(first_frame, [x, y, w, h])
    result = tracker.track(next_frame)      # .bbox, .score, .state, .search_boxes, .timings
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "compiled_artifacts"
# pysot's tracking hyperparameters for each checkpoint (its experiments/*/config.yaml)
VARIANTS = {
    "r50_lt": {"artifact": "siamrpn_pp_r50_lt_c1", "penalty_k": 0.05, "window_influence": 0.28, "lr": 0.22},
    "r50": {"artifact": "siamrpn_pp_r50_c1", "penalty_k": 0.05, "window_influence": 0.42, "lr": 0.38},
}
DEFAULT_VARIANT = "r50_lt"

EXEMPLAR_SIZE = 127      # template crop
INSTANCE_SIZE = 255      # search crop (the compiled search encoder's input size)
SCORE_SIZE = 25          # (255 - 127) / 8 + 1 + 8
ANCHOR_STRIDE = 8
ANCHOR_RATIOS = (0.33, 0.5, 1, 2, 3)
ANCHOR_SCALES = (8,)
ANCHOR_NUM = len(ANCHOR_RATIOS) * len(ANCHOR_SCALES)
CONTEXT_AMOUNT = 0.5
PWORD = 64               # channel block of the head's int8 layout
# Order of the six correlation branches: template-encoder outputs, search-encoder outputs and the
# xcorr head's inputs all follow it.
BRANCHES = ("cls2", "loc2", "cls3", "loc3", "cls4", "loc4")

TRACKING, LOW_CONF, SEARCHING = "TRACKING", "LOW CONF", "SEARCHING"


@dataclass
class TrackerConfig:
    """Defaults are the r50_lt checkpoint's; TrackerConfig.for_variant() gives each checkpoint's."""
    penalty_k: float = 0.05            # penalty for scale / aspect-ratio change between frames
    window_influence: float = 0.28     # weight of the cosine window that favours small motion
    lr: float = 0.22                   # box-size update rate
    conf_low: float = 0.8              # below: hold the box (and, with redetect, the target is lost)
    redetect: bool = False             # search for a lost target in a 2x2 grid of crops
    conf_high: float = 0.985           # redetect: above this the target counts as found again
    tile_offset: float = 0.375         # redetect: grid offset from the last position, x 255 px
    lost_window_influence: float = 0.001

    @classmethod
    def for_variant(cls, variant=DEFAULT_VARIANT, **overrides):
        v = VARIANTS[variant]
        kw = {k: v[k] for k in ("penalty_k", "window_influence", "lr")}
        kw.update({k: val for k, val in overrides.items() if val is not None})
        return cls(**kw)


@dataclass
class TrackResult:
    bbox: tuple                        # x, y, w, h in frame pixels
    score: float                       # foreground score of the chosen anchor
    state: str                         # TRACKING, LOW CONF or SEARCHING
    search_boxes: list                 # frame regions searched this frame, (x, y, w, h) each
    timings: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------------------------
# Crop, anchors, decode (pysot geometry)
# ---------------------------------------------------------------------------------------------

def get_subwindow(img, pos, model_sz, original_sz, avg_chans):
    """Square crop of side round(original_sz) centred at pos, resized to model_sz. Parts outside
    the frame are filled with the frame's mean colour. Same pixels as pysot's get_subwindow, but
    only the crop is padded, never the whole frame."""
    sz = int(round(original_sz))
    im_h, im_w = img.shape[:2]
    c = (sz + 1) / 2
    x1, y1 = int(math.floor(pos[0] - c + 0.5)), int(math.floor(pos[1] - c + 0.5))   # pysot's rounding
    x2, y2 = x1 + sz, y1 + sz
    if x1 >= 0 and y1 >= 0 and x2 <= im_w and y2 <= im_h:
        patch = img[y1:y2, x1:x2]
    else:
        patch = np.empty((sz, sz, 3), np.uint8)
        patch[:] = avg_chans.astype(np.uint8)      # pysot assigns the float mean into uint8
        sx1, sy1, sx2, sy2 = max(x1, 0), max(y1, 0), min(x2, im_w), min(y2, im_h)
        if sx2 > sx1 and sy2 > sy1:
            patch[sy1 - y1:sy2 - y1, sx1 - x1:sx2 - x1] = img[sy1:sy2, sx1:sx2]
    if sz != model_sz:
        patch = cv2.resize(patch, (model_sz, model_sz))
    return patch


def generate_anchors(score_size=SCORE_SIZE):
    """pysot's anchors, (cx, cy, w, h) per (anchor, row, col). The base size stride*stride and the
    two int() truncations are the geometry the checkpoint was trained with: without them every
    decoded box is slightly too large and the smoothed size update grows it frame after frame."""
    size = ANCHOR_STRIDE * ANCHOR_STRIDE
    wh = []
    for r in ANCHOR_RATIOS:
        ws = int(math.sqrt(size * 1.0 / r))
        hs = int(ws * r)
        for s in ANCHOR_SCALES:
            wh.append([ws * s, hs * s])
    wh = np.array(wh, np.float32)
    ori = -(score_size // 2) * ANCHOR_STRIDE
    xx, yy = np.meshgrid([ori + ANCHOR_STRIDE * d for d in range(score_size)],
                         [ori + ANCHOR_STRIDE * d for d in range(score_size)])
    n = score_size * score_size
    return np.stack([np.tile(xx.ravel(), ANCHOR_NUM), np.tile(yy.ravel(), ANCHOR_NUM),
                     np.repeat(wh[:, 0], n), np.repeat(wh[:, 1], n)], 1).astype(np.float32)


def decode(cls, loc, anchors):
    """cls (10, 25, 25), loc (20, 25, 25) -> foreground score (N,) and boxes (4, N) as
    (dx, dy, w, h) in search-crop pixels relative to the crop centre."""
    c = cls.reshape(2, -1)
    m = np.maximum(c[0], c[1])
    e0, e1 = np.exp(c[0] - m), np.exp(c[1] - m)
    score = e1 / (e0 + e1)
    d = loc.reshape(4, -1)
    box = np.empty_like(d)
    box[0] = d[0] * anchors[:, 2] + anchors[:, 0]
    box[1] = d[1] * anchors[:, 3] + anchors[:, 1]
    box[2] = np.exp(np.clip(d[2], -10, 10)) * anchors[:, 2]
    box[3] = np.exp(np.clip(d[3], -10, 10)) * anchors[:, 3]
    return score, box


# ---------------------------------------------------------------------------------------------
# The compiled models on one AIPU core
# ---------------------------------------------------------------------------------------------

class _Encoder:
    """A compiled encoder: uint8 BGR crop in (int8 lookup table into a padded buffer), int8 out."""

    def __init__(self, ctx, model_json):
        self.model = ctx.load_model(str(model_json))
        self.in_info = self.model.inputs()[0]
        self.out_infos = self.model.outputs()
        if self.in_info.shape[0] != 1:
            raise ValueError(f"{model_json}: expected a batch-1 model built for one core")
        q = np.round(np.arange(256, dtype=np.float32) / np.float32(self.in_info.scale)
                     + self.in_info.zero_point)
        self.lut = np.clip(q, -128, 127).astype(np.int8)  # input quantization is affine: exact
        self.inp = np.full(self.in_info.shape, self.in_info.zero_point, np.int8)
        self.view = self.inp[tuple(slice(b, b + n) for (b, _), n in
                                   zip(self.in_info.padding, self.in_info.unpadded_shape))]
        self.outs = [np.zeros(o.shape, np.int8) for o in self.out_infos]
        self.instance = None

    def stage(self, crop):
        self.view[0] = self.lut[crop]

    def run(self):
        self.instance.run([self.inp], self.outs)
        return self.outs


class MetisSiamRPN:
    """The three compiled models on one connection to one sub-device (one AIPU core).

    The template encoder's constants take the whole L2 memory of the core, so it is loaded only
    while a template is encoded, on a connection of its own that is released afterwards; the
    search encoder and the xcorr head then share the core for the rest of the sequence."""

    def __init__(self, artifact_dir, variant=DEFAULT_VARIANT, device=None):
        from axelera.runtime import Context

        self.variant = variant
        art = Path(artifact_dir)
        paths = {n: art / n / "model.json" for n in ("template_encoder", "search_encoder", "xcorr_head")}
        for p in list(paths.values()) + [art / "head_params.json"]:
            if not p.exists():
                raise FileNotFoundError(f"{p} not found; run scripts/fetch_artifacts.sh or pass the artifact dir")
        params = json.loads((art / "head_params.json").read_text())
        self.kernel_scale = [float(params["kernel_scale"][b]) for b in BRANCHES]
        self.zp_scale = [float(params["zero_point_correction_scale"][b]) for b in BRANCHES]
        self.ctx = Context()
        self.device = device
        self.template = _Encoder(self.ctx, paths["template_encoder"])
        self.search = _Encoder(self.ctx, paths["search_encoder"])
        self.head_model = self.ctx.load_model(str(paths["xcorr_head"]))
        self.head_in = [np.zeros(t.shape, t.dtype) for t in self.head_model.inputs()]
        self.head_out = [np.zeros(t.shape, t.dtype) for t in self.head_model.outputs()]
        if len(self.head_in) != 18 or len(self.head_out) != 2:
            raise ValueError(f"{paths['xcorr_head']}: unexpected inputs/outputs")
        # the search encoder's int8 NHWC outputs are the head's blocked (H, W, C/64, 64) inputs:
        # same bytes, so the head reads them through views without a copy
        self._search_views = [o.reshape(o.shape[1], o.shape[2], o.shape[3] // PWORD, PWORD)
                              for o in self.search.outs]
        self.conn = self.head = None
        self._connect_tracking()

    def _connect(self):
        """A fresh connection to one sub-device. The instances on the old one are released first:
        an instance keeps its sub-device reserved until it is released itself."""
        for inst in (self.template.instance, self.search.instance, self.head):
            if inst is not None:
                inst.release()
        self.template.instance = self.search.instance = self.head = None
        if self.conn is not None:
            self.conn.release()
        self.conn = self.ctx.device_connect(self.device, 1)
        return self.conn

    def _connect_tracking(self):
        conn = self._connect()
        self.search.instance = conn.load_model_instance(self.search.model, num_sub_devices=1, aipu_cores=1)
        self.head = conn.load_model_instance(self.head_model, num_sub_devices=1, aipu_cores=1)

    def encode_template(self, crop):
        """127x127 uint8 crop -> the head's int8 kernels and zero-point corrections."""
        conn = self._connect()
        self.template.instance = conn.load_model_instance(self.template.model, num_sub_devices=1, aipu_cores=1)
        self.template.stage(crop)
        raw = self.template.run()
        kernels = [((o[0].astype(np.float32) - info.zero_point) * np.float32(info.scale))
                   for o, info in zip(raw, self.template.out_infos)]           # (5, 5, C) float
        self._connect_tracking()                                               # frees the template's L2
        for i, k in enumerate(kernels):
            # Kernels are quantized with the scale the head was built with. The search features
            # are post-ReLU int8 with zero point -128, so xcorr(q + 128, k) = xcorr(q, k) +
            # 128 * sum(k): the second term is one constant per channel, passed as an input.
            kq = np.clip(np.round(k / self.kernel_scale[i]), -127, 127).astype(np.int8)
            c = kq.shape[2]
            self.head_in[6 + i][...] = kq.reshape(5, 5, c // PWORD, PWORD).transpose(2, 0, 1, 3)[:, :, :, None, :]
            corr = 128.0 * kq.astype(np.float64).sum(axis=(0, 1)) * self.zp_scale[i]
            self.head_in[12 + i][...] = corr.astype(np.float32).reshape(1, 1, c // PWORD, PWORD)

    def run_search(self, crop):
        """255x255 uint8 crop -> cls (10, 25, 25), loc (20, 25, 25) float32, device ms."""
        self.search.stage(crop)
        t0 = time.perf_counter()
        self.search.run()
        t1 = time.perf_counter()
        self.head_in[:6] = self._search_views
        self.head.run(self.head_in, self.head_out)
        t2 = time.perf_counter()
        cls = self.head_out[0].reshape(-1, PWORD)[:, :2 * ANCHOR_NUM].T.reshape(2 * ANCHOR_NUM, SCORE_SIZE, SCORE_SIZE)
        loc = self.head_out[1].reshape(-1, PWORD)[:, :4 * ANCHOR_NUM].T.reshape(4 * ANCHOR_NUM, SCORE_SIZE, SCORE_SIZE)
        return cls, loc, (t1 - t0) * 1e3, (t2 - t1) * 1e3

    def dispatch(self):
        """Search encoder + xcorr head on the inputs already staged (for benchmark.py)."""
        self.search.run()
        self.head.run(self.head_in, self.head_out)

    def release(self):
        self.ctx.release()


def load_model(variant=DEFAULT_VARIANT, artifact_dir=None, device=None) -> MetisSiamRPN:
    """variant: "r50_lt" (default) or "r50". artifact_dir defaults to compiled_artifacts/<build>."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {sorted(VARIANTS)}, got {variant!r}")
    return MetisSiamRPN(artifact_dir or ARTIFACTS / VARIANTS[variant]["artifact"], variant, device)


# ---------------------------------------------------------------------------------------------
# Tracker
# ---------------------------------------------------------------------------------------------

class Tracker:
    """pysot's SiamRPN++ tracking loop on the Metis model. One frame at a time on one AIPU core:
    each search crop is centred on the previous frame's result."""

    def __init__(self, model: MetisSiamRPN, cfg: TrackerConfig | None = None):
        self.model = model
        self.cfg = cfg or TrackerConfig.for_variant(model.variant)
        self.anchors = generate_anchors()
        hann = np.hanning(SCORE_SIZE)
        self.window = np.tile(np.outer(hann, hann).ravel(), ANCHOR_NUM)
        self.lost = False

    def initialize(self, img, bbox):
        """Encode the target in the first frame. bbox = (x, y, w, h) in pixels."""
        x, y, w, h = (float(v) for v in bbox)
        if w <= 0 or h <= 0:
            raise ValueError(f"empty box {bbox}")
        self.center = np.array([x + (w - 1) / 2, y + (h - 1) / 2], np.float32)
        self.size = np.array([w, h], np.float32)
        self.avg_chans = np.mean(img, axis=(0, 1))
        self.lost = False
        z = get_subwindow(img, self.center, EXEMPLAR_SIZE, round(self._s_z()), self.avg_chans)
        self.model.encode_template(z)

    def _s_z(self):
        w, h = float(self.size[0]), float(self.size[1])
        ctx = CONTEXT_AMOUNT * (w + h)
        return math.sqrt((w + ctx) * (h + ctx))

    def _search(self, img, center, s_x, tm):
        t0 = time.perf_counter()
        x = get_subwindow(img, center, INSTANCE_SIZE, round(s_x), self.avg_chans)
        tm["crop"] = tm.get("crop", 0.0) + (time.perf_counter() - t0) * 1e3
        cls, loc, enc_ms, head_ms = self.model.run_search(x)
        tm["search_encoder"] = tm.get("search_encoder", 0.0) + enc_ms
        tm["xcorr_head"] = tm.get("xcorr_head", 0.0) + head_ms
        return cls, loc

    def _tile_centers(self, img):
        ih, iw = img.shape[:2]
        step = INSTANCE_SIZE * self.cfg.tile_offset
        return [np.array([np.clip(self.center[0] + dx, 0, iw), np.clip(self.center[1] + dy, 0, ih)], np.float32)
                for dy in (-step, step) for dx in (-step, step)]

    def track(self, img) -> TrackResult:
        cfg = self.cfg
        t_start = time.perf_counter()
        tm = {}
        w, h = float(self.size[0]), float(self.size[1])
        lost = cfg.redetect and self.lost
        if lost:
            # 2x2 grid of 255x255 crops at the frame's own scale around the last position; the
            # crop whose score map peaks highest is decoded
            best = None
            centers = self._tile_centers(img)
            for c in centers:
                cls, loc = self._search(img, c, INSTANCE_SIZE, tm)
                score, box = decode(cls, loc, self.anchors)
                if best is None or score.max() > best[0].max():
                    best = (score, box, c)
            score, box, crop_center = best
            scale, s_x, win = 1.0, float(INSTANCE_SIZE), cfg.lost_window_influence
        else:
            s_x = self._s_z() * (INSTANCE_SIZE / EXEMPLAR_SIZE)
            scale = INSTANCE_SIZE / s_x
            crop_center = self.center.copy()
            centers = [crop_center]
            cls, loc = self._search(img, crop_center, s_x, tm)
            score, box = decode(cls, loc, self.anchors)
            win = cfg.window_influence

        t0 = time.perf_counter()

        def change(r):
            return np.maximum(r, 1.0 / r)

        def sz(ww, hh):
            pad = (ww + hh) * 0.5
            return np.sqrt((ww + pad) * (hh + pad))

        s_c = change(sz(box[2], box[3]) / sz(w * scale, h * scale))
        r_c = change((w / h) / (box[2] / box[3]))
        penalty = np.exp(-(r_c * s_c - 1) * cfg.penalty_k)
        pscore = penalty * score * (1 - win) + self.window * win
        best = int(np.argmax(pscore))
        b = box[:, best] / scale
        best_score = float(score[best])
        if best_score >= cfg.conf_low:
            lr = penalty[best] * score[best] * cfg.lr
            cx, cy = b[0] + crop_center[0], b[1] + crop_center[1]
            nw, nh = w * (1 - lr) + b[2] * lr, h * (1 - lr) + b[3] * lr
        else:                                    # not confident: hold the box where it was
            cx, cy, nw, nh = self.center[0], self.center[1], w, h
        ih, iw = img.shape[:2]
        cx, cy = float(np.clip(cx, 0, iw)), float(np.clip(cy, 0, ih))
        nw, nh = float(np.clip(nw, 10, iw)), float(np.clip(nh, 10, ih))
        self.center = np.array([cx, cy], np.float32)
        self.size = np.array([nw, nh], np.float32)
        if cfg.redetect:
            if best_score < cfg.conf_low:
                self.lost = True
            elif best_score > cfg.conf_high:
                self.lost = False
        state = SEARCHING if (cfg.redetect and self.lost) else (TRACKING if best_score >= cfg.conf_low else LOW_CONF)
        tm["decode"] = (time.perf_counter() - t0) * 1e3
        tm["total"] = (time.perf_counter() - t_start) * 1e3
        search_boxes = [(float(c[0] - s_x / 2), float(c[1] - s_x / 2), s_x, s_x) for c in centers]
        return TrackResult((cx - nw / 2, cy - nh / 2, nw, nh), best_score, state, search_boxes, tm)
