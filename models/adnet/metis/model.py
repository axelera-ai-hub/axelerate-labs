"""ADNet-R18 lane detection, int8 on Metis.

One dashcam frame in, up to 5 lane lines out. The host cuts the road region out of the frame and
resizes it to 800x320; Metis runs the network in three parts (the ResNet-18 backbone with the FPN
laterals, the start-point heads, and the lane ROI head); the host runs the small steps between
them (the attention block of the FPN, the deformable conv, anchor building and ROI sampling, the
classifier) and the lane NMS.

The steps are chained with the Voyager SDK pipeline API (`axelera.runtime.op`), so several frames
are in flight at once: the backbone runs on 2 AIPU cores, the start-point heads and the ROI head on
1 core each. The host steps are TorchScript modules, which run without holding the Python GIL.

    load_model(...)          the compiled models and host steps, as one LaneDetector
    LaneDetector.stream()    video frames in, (frame, lanes) out, many frames in flight
    LaneDetector.detect()    one BGR frame -> a list of lanes, each a (K, 2) array of frame pixels

See IMPLEMENTATION.md.
"""

from __future__ import annotations

import contextlib
import logging
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision  # noqa: F401  registers torchvision::deform_conv2d, used by the host step H2
from axelera.runtime import op, scheduler

HERE = Path(__file__).resolve().parent
DEFAULT_ARTIFACT = HERE / "compiled_artifacts" / "adnet_r18_metis"

ACCELERATOR = "Metis"
CORES = 4  # AIPU cores of the chip
BACKBONE_CORES = 2  # AIPU cores for the backbone; the heads and the ROI head get one core each
IN_FLIGHT = 8  # frames in flight in stream()
WORKERS = 8  # host worker threads of the SDK scheduler

IMG_W, IMG_H = 800, 320  # network input: the road region, resized
N_OFFSETS = 72  # points per lane, evenly spaced in y
N_STRIPS = N_OFFSETS - 1
CONF_THRES = 0.3
NMS_THRES = 45.0  # mean x distance (input pixels) under which two lanes are the same lane
MAX_LANES = 5
ANCHOR_YS = np.linspace(1, 0, N_OFFSETS)  # lane point rows, 1 = bottom of the crop
DEFAULT_CROP = (0, 400, 1280, 280)  # road region (x, y, w, h) of a 1280x720 dashcam frame
ANCHORS = (100, 500)  # start points kept per frame: 100 (default, faster) or 500 (the original model)

# The compiled models do not keep the ONNX output order: their outputs are matched by shape.
M1_OUT_SHAPES = [(1, 64, 40, 100), (1, 64, 20, 50), (1, 64, 10, 25)]
M2_OUT_SHAPES = [(1, 2, 40, 100), (1, 36, 10, 25)]

_HOST: dict = {}  # (anchors, step) -> TorchScript module; shared by every pipeline copy

# The SDK has fused output kernels ("postambles") only for Ultralytics models and warns, once per
# compiled model, that none matches. Nothing can match ADNet's outputs, so drop that warning.
logging.getLogger("axelera.runtime2.op.fusion.rules").addFilter(
    lambda r: "postamble did not fire" not in r.getMessage())


def _by_shape(outs, shapes):
    outs = [np.asarray(o) for o in outs]
    return tuple(next(o for o in outs if o.shape == s) for s in shapes)


def _t(x):
    return torch.from_numpy(np.asarray(x))


def check_crop(crop, width=None, height=None) -> tuple:
    """The road region as (x, y, w, h). Video frames are cropped on their I420 planes, where the
    colour planes are half size: x, y and w must be even and h a multiple of 4."""
    crop = tuple(int(v) for v in crop)
    if len(crop) != 4 or min(crop) < 0 or crop[2] == 0 or crop[3] == 0:
        raise ValueError(f"crop {crop}: expected x,y,w,h with w, h > 0")
    x, y, w, h = crop
    if x % 2 or y % 2 or w % 2 or h % 4:
        raise ValueError(f"crop {crop}: x, y and w must be even and h a multiple of 4")
    if width is not None and (x + w > width or y + h > height):
        raise ValueError(f"crop {crop} does not fit in the {width}x{height} frame")
    return crop


# ---------------------------------------------------------------------------------------------
# Host steps, as pipeline operators


class RoadCrop(op.Operator):
    """Frame -> road region -> 800x320 uint8 BGR. A decoded video frame (I420) is cropped on its
    planes first, so only the road rows are colour-converted; a NumPy frame is taken as BGR."""

    crop: tuple = DEFAULT_CROP

    def __call__(self, img):
        x, y, w, h = self.crop
        if isinstance(img, np.ndarray):
            check_crop(self.crop, img.shape[1], img.shape[0])
            bgr = img[y : y + h, x : x + w]
        else:
            a, fw, fh = img.to_numpy(), img.width, img.height  # I420: Y plane, then U, V at half size
            if a.shape[:2] != (fh * 3 // 2, fw):
                raise ValueError(f"expected a packed I420 frame of {fh * 3 // 2}x{fw}, got {a.shape}")
            check_crop(self.crop, fw, fh)
            u = a[fh : fh + fh // 4].reshape(fh // 2, fw // 2)
            v = a[fh + fh // 4 : fh + fh // 2].reshape(fh // 2, fw // 2)
            yuv = np.empty((h * 3 // 2, w), np.uint8)
            yuv[:h] = a[y : y + h, x : x + w]
            yuv[h : h + h // 4] = u[y // 2 : (y + h) // 2, x // 2 : (x + w) // 2].reshape(h // 4, w)
            yuv[h + h // 4 :] = v[y // 2 : (y + h) // 2, x // 2 : (x + w) // 2].reshape(h // 4, w)
            bgr = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)
        return cv2.resize(bgr, (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR)


class H1(op.Operator):
    """The FPN attention block on the top level and the FPN top-down adds. Out: (s3, l5)."""

    anchors: int = 100

    def __call__(self, *lats):
        with torch.inference_mode():
            s3, l5 = _HOST[self.anchors, "h1"](*(_t(t) for t in _by_shape(lats, M1_OUT_SHAPES)))
        return s3.numpy(), l5.numpy()


class H2(op.Operator):
    """FPN conv on the top level, the deformable conv, the strongest start points as anchors and 72
    bilinear samples along each anchor. Out: (ROI tensor 1x64x72xN, anchors Nx78)."""

    anchors: int = 100

    def __call__(self, m2_out, l5):
        hm_theta, offset = _by_shape(m2_out, M2_OUT_SHAPES)
        with torch.inference_mode():
            roi, anchors = _HOST[self.anchors, "h2"](_t(l5), _t(hm_theta), _t(offset))
        return roi.numpy(), anchors.numpy()


class H3(op.Operator):
    """LayerNorm, class and regression layers, then (if `decode`) lane NMS and decode.
    Out: lanes in frame pixels, or the raw proposals (N, 78) with decode=False."""

    anchors: int = 100
    crop: tuple = DEFAULT_CROP
    decode: bool = True

    def __call__(self, m3_out, anchors):
        with torch.inference_mode():
            props = _HOST[self.anchors, "h3"](_t(m3_out), _t(anchors)).numpy()
        if not self.decode:
            return props
        x, y, w, h = self.crop
        return [np.stack([x + ln[:, 0] * w, y + ln[:, 1] * h], 1) for ln in nms_decode(props)]


def nms_decode(p, conf_thres=CONF_THRES, nms_thres=NMS_THRES, max_lanes=MAX_LANES):
    """Proposals (N, 78) -> lanes, each a (K, 2) array of (x, y) normalized to the crop, y=0 top,
    ordered top to bottom. A proposal is [2 class logits, start y, start x, theta, length, 72 x
    positions]. The upstream lane NMS, in NumPy."""
    p = np.asarray(p, np.float64)
    e = np.exp(p[:, :2] - p[:, :2].max(1, keepdims=True))
    score = e[:, 1] / e.sum(1)
    keep = score > conf_thres
    p, score = p[keep], score[keep]
    if len(p) == 0:
        return []
    xs = p[:, 6:]
    valid = (xs >= 0) & (xs <= IMG_W) & (xs != 0)
    p[:, 2] = np.where(valid.any(1), valid.argmax(1), N_OFFSETS) / N_STRIPS  # start row: first valid x
    # greedy NMS; distance = mean |dx| over the rows both lanes cover
    order = np.argsort(-score, kind="stable")
    start = (p[:, 2] * N_STRIPS + 0.5).astype(int)
    ln = p[:, 5]
    end = np.minimum((start + ln - 1 + 0.5 - (ln - 1 < 0)).astype(int), N_OFFSETS - 1)
    rows = np.arange(N_OFFSETS)
    span = (rows >= start[:, None]) & (rows <= end[:, None])
    common = span[:, None, :] & span[None, :, :]
    cnt = common.sum(-1)
    dist = (np.abs(xs[:, None, :] - xs[None, :, :]) * common).sum(-1)
    suppress = (cnt > 0) & (dist < nms_thres * cnt)
    kept, removed = [], np.zeros(len(p), bool)
    for a in order:
        if removed[a]:
            continue
        kept.append(a)
        if len(kept) >= max_lanes:
            break
        removed |= suppress[a]
    lanes = []
    for a in kept:
        lx = p[a, 6:] / IMG_W
        length = int(round(p[a, 5]))
        s = min(max(0, int(round(p[a, 2] * N_STRIPS))), N_STRIPS)
        e_ = min(s + length - 1, N_OFFSETS - 1)
        inside = (lx[:s] >= 0) & (lx[:s] <= 1)
        mask = ~(inside[::-1].cumprod()[::-1].astype(bool))
        lx = lx.copy()
        lx[e_ + 1 :] = -2
        lx[:s][mask] = -2
        ok = lx >= 0
        if ok.sum() <= 1:
            continue
        lanes.append(np.stack([lx[ok][::-1], ANCHOR_YS[ok][::-1]], 1))
    return lanes


# ---------------------------------------------------------------------------------------------
# The detector


def _load_host(artifact_dir: Path, anchors: int) -> None:
    for step in ("h1", "h2", "h3"):
        if (anchors, step) not in _HOST:
            _HOST[anchors, step] = torch.jit.load(str(artifact_dir / f"host/{step}_a{anchors}.pt"))


def build_pipeline(artifact_dir, crop=DEFAULT_CROP, anchors=100, backbone_cores=BACKBONE_CORES, pre=True,
                   decode=True):
    """The whole model as one SDK pipeline: road crop (if `pre`, else the input is the 800x320 BGR
    road image), the three compiled models and the host steps between them, lane NMS and decode
    (if `decode`, else the output is the raw proposals). Not optimized; call .optimized()."""
    d = Path(artifact_dir)
    m3 = "m3_roi.axm" if anchors == 500 else f"m3_roi_a{anchors}.axm"
    steps = [RoadCrop(crop=tuple(crop))] if pre else []
    # backbone_cores=0: no fixed cores, the scheduler shares every core between the three models
    m1_cores, head_cores = (backbone_cores, 1) if backbone_cores else (None, None)
    return op.seq(
        *steps,
        op.totensor(),
        op.load(str(d / "m1_backbone.axm"), core_allocation=m1_cores),
        H1(anchors=anchors),
        op.par(op.seq(op.itemgetter(0), op.load(str(d / "m2_heads.axm"), core_allocation=head_cores)),
               op.itemgetter(1)),
        H2(anchors=anchors),
        op.par(op.seq(op.itemgetter(0), op.load(str(d / m3), core_allocation=head_cores)), op.itemgetter(1)),
        H3(anchors=anchors, crop=tuple(crop), decode=decode),
    )


class LaneDetector:
    """ADNet-R18 on Metis, with the SDK scheduler that runs it. Release it with release()."""

    def __init__(self, artifact_dir=DEFAULT_ARTIFACT, crop=DEFAULT_CROP, anchors=100,
                 backbone_cores=BACKBONE_CORES, workers=WORKERS, pre=True, decode=True) -> None:
        artifact_dir = Path(artifact_dir)
        if anchors not in ANCHORS:
            raise ValueError(f"anchors must be one of {ANCHORS}")
        m3 = "m3_roi.axm" if anchors == 500 else f"m3_roi_a{anchors}.axm"
        for name in ("m1_backbone.axm", "m2_heads.axm", m3, f"host/h1_a{anchors}.pt"):
            if not (artifact_dir / name).exists():
                raise FileNotFoundError(f"{artifact_dir / name} not found: run scripts/fetch_artifacts.sh")
        torch.set_num_threads(1)  # each host step is small; parallelism comes from frames in flight
        _load_host(artifact_dir, anchors)
        self.crop, self.anchors = check_crop(crop), anchors
        self._stack = contextlib.ExitStack()
        self.scheduler = self._stack.enter_context(scheduler.create(num_workers=workers))
        self.artifact_dir, self.backbone_cores = artifact_dir, backbone_cores
        self.pipeline = build_pipeline(artifact_dir, self.crop, anchors, backbone_cores, pre, decode).optimized()

    def stream(self, frames, in_flight=IN_FLIGHT):
        """Frames (decoded video frames from axelera.runtime.cv, or BGR NumPy arrays) in, (frame,
        lanes) out, in order, with up to `in_flight` frames in the pipeline at once."""
        yield from self.pipeline.stream(frames, max_in_flight=in_flight)

    def detect(self, frame_bgr: np.ndarray) -> list[np.ndarray]:
        """One BGR frame -> lanes, each a (K, 2) array of (x, y) frame pixels, top to bottom (the
        last point is nearest the car). For video, stream() is faster: it keeps frames in flight."""
        for _, lanes in self.stream(iter([frame_bgr]), in_flight=1):
            return lanes
        return []

    predict = detect

    def release(self) -> None:
        self._stack.close()


def load_model(artifact_dir=None, crop=DEFAULT_CROP, anchors=100, backbone_cores=BACKBONE_CORES,
               workers=WORKERS) -> LaneDetector:
    """The compiled model; the path defaults to the gitignored compiled_artifacts/ folder that
    scripts/fetch_artifacts.sh fills. `crop` is the road region (x, y, w, h) of your frames."""
    return LaneDetector(artifact_dir or DEFAULT_ARTIFACT, crop, anchors, backbone_cores, workers)


LANE_COLORS = ((0, 255, 0), (0, 200, 255), (255, 128, 0), (255, 0, 255), (0, 255, 255))


def draw_lanes(img_bgr: np.ndarray, lanes, thickness: int = 5, scale: float = 1.0) -> None:
    """Lanes in place, coloured left to right (by x at the bottom), so colours stay stable."""
    lanes = sorted(lanes, key=lambda ln: ln[np.argmax(ln[:, 1]), 0])
    for i, ln in enumerate(lanes):
        pts = np.round(ln * scale).astype(np.int32)
        cv2.polylines(img_bgr, [pts], False, LANE_COLORS[i % len(LANE_COLORS)], thickness, cv2.LINE_AA)
