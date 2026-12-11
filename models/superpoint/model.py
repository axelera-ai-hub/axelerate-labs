"""SuperPoint keypoint detection and description on the Axelera AIPU.

    import model
    with model.load_model() as sp:              # compiled_artifacts/superpoint_c1, one instance per core
        feat = sp.detect(frame)                 # keypoints (N, 2), scores (N,), descriptors (N, 256)
        for feat in sp.detect_stream(frames):   # all instances at once, results in frame order
            ...

What runs where:

    host            resize to 640x480, grayscale, int8 quantize
    Metis, 1 core   SuperPoint encoder and both heads (int8) -> score logits + descriptor map
    host            softmax over 65, pixel-shuffle to a 480x640 heatmap, NMS, threshold, border,
                    bilinear descriptor sampling

The compiled model is a 1-core build. Frames are independent, so `load_model()` loads one
instance of it on each of the card's AIPU cores and `detect_stream` keeps them all busy; the host
decode of one frame then overlaps the device work and decode of the others.

NumPy, OpenCV and `axelera.runtime` only.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import dataclasses
from pathlib import Path
from queue import Queue
import time
from typing import Iterable, Iterator

import cv2
import numpy as np

import axelera.runtime as axr

HERE = Path(__file__).resolve().parent
ARTIFACT_DIR = HERE / "compiled_artifacts" / "superpoint_c1"
CORES_PER_INSTANCE = 1  # the build is a 1-core kernel
MAX_INSTANCES = 4  # AIPU cores on one Metis chip

CELL = 8  # 3 max-pools in the encoder: one 8x8 cell per output position
DESC_DIM = 256
SCORE_CHANNELS = 65  # 64 pixels of a cell + 1 "no keypoint" bin


@dataclasses.dataclass
class DetectorConfig:
    """Keypoint selection on the heatmap."""

    threshold: float = 0.005  # keep NMS peaks with a confidence above this
    nms_radius: int = 4  # NMS window is (2 r + 1)^2 px of the model frame
    border: int = 4  # drop keypoints this close to the frame edge
    max_keypoints: int = 0  # keep the highest-scoring K; 0 keeps all


@dataclasses.dataclass
class Features:
    """One frame's detections, in the model frame (640x480 by default), sorted by score."""

    keypoints: np.ndarray  # (N, 2) float32 (x, y)
    scores: np.ndarray  # (N,) float32 heatmap confidence
    descriptors: np.ndarray  # (N, 256) float32, unit length
    heatmap: np.ndarray  # (H, W) float32 per-pixel keypoint confidence, before NMS
    detect_ms: float = 0.0  # preprocess + device + decode

    def __len__(self) -> int:
        return len(self.keypoints)


# ----------------------------------------------------------------------------------------------
# Host-side decoding
# ----------------------------------------------------------------------------------------------


def heatmap_from_logits(logits: np.ndarray) -> np.ndarray:
    """(Hc, Wc, 65) score logits -> (8 Hc, 8 Wc) confidence map: softmax over the 65 channels, drop
    the "no keypoint" bin, and put the 64 values of each cell back on its 8x8 pixels."""
    hc, wc, _ = logits.shape
    e = np.exp(logits - logits.max(axis=-1, keepdims=True))
    prob = e[..., :-1] / e.sum(axis=-1, keepdims=True)
    return np.ascontiguousarray(prob.reshape(hc, wc, CELL, CELL).transpose(0, 2, 1, 3).reshape(hc * CELL, wc * CELL))


def _max_pool(x: np.ndarray, radius: int) -> np.ndarray:
    """(2r+1)x(2r+1) max filter, stride 1, same size (a max-pool with -inf padding)."""
    k = 2 * radius + 1
    return cv2.dilate(np.ascontiguousarray(x, np.float32), np.ones((k, k), np.uint8))


def simple_nms(scores: np.ndarray, radius: int) -> np.ndarray:
    """SuperPoint's NMS: the local maxima of the score map, then two rounds that suppress
    the neighbourhood of the maxima found so far and add the maxima of what is left. Returns the
    score map with every non-maximum set to 0."""
    if radius <= 0:
        return scores.copy()  # a copy: callers zero the border in place
    max_mask = scores == _max_pool(scores, radius)
    for _ in range(2):
        supp_mask = _max_pool(max_mask.astype(np.float32), radius) > 0
        supp_scores = np.where(supp_mask, 0, scores)
        new_max = supp_scores == _max_pool(supp_scores, radius)
        max_mask |= new_max & ~supp_mask
    return np.where(max_mask, scores, 0).astype(np.float32)


def sample_descriptors(desc_q: np.ndarray, scale: float, zero_point: int, keypoints: np.ndarray) -> np.ndarray:
    """Bilinearly sample unit-length descriptors at model-frame keypoints.

    `desc_q` is the int8 (Hc, Wc, 256) descriptor map. Each of the four neighbouring cell
    descriptors is dequantized and L2-normalized, blended with the bilinear weights, and the result
    is normalized again: the same as normalizing the whole map and sampling it, for only 4 N cells.
    Cell (i, j) of the map is centred on model-frame pixel (8 j + 3.5, 8 i + 3.5), so pixel x lies
    at cell coordinate (x + 0.5) / 8 - 0.5. Keypoints are at least `border` px from the edge, so
    the four cells always exist; the clip only guards a zero border.
    """
    hc, wc, _ = desc_q.shape
    u = (keypoints[:, 0] + 0.5) / CELL - 0.5
    v = (keypoints[:, 1] + 0.5) / CELL - 0.5
    u = np.clip(u, 0, wc - 1)
    v = np.clip(v, 0, hc - 1)
    x0 = np.minimum(np.floor(u).astype(np.int64), wc - 2)
    y0 = np.minimum(np.floor(v).astype(np.int64), hc - 2)
    fx, fy = (u - x0)[:, None], (v - y0)[:, None]

    def corner(y, x):
        d = (desc_q[y, x].astype(np.float32) - zero_point) * scale
        return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)

    out = ((1 - fy) * ((1 - fx) * corner(y0, x0) + fx * corner(y0, x0 + 1))
           + fy * ((1 - fx) * corner(y0 + 1, x0) + fx * corner(y0 + 1, x0 + 1)))
    return (out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)).astype(np.float32)


def select_keypoints(heatmap: np.ndarray, cfg: DetectorConfig) -> tuple[np.ndarray, np.ndarray]:
    """NMS, threshold and border removal on the heatmap. Returns (N, 2) float32 (x, y) keypoints
    and their (N,) scores, highest score first (at most `max_keypoints` when it is set)."""
    h, w = heatmap.shape
    peaks = simple_nms(heatmap, cfg.nms_radius)
    b = cfg.border
    if b > 0:
        peaks[:b], peaks[h - b:], peaks[:, :b], peaks[:, w - b:] = 0, 0, 0, 0
    ys, xs = np.nonzero(peaks > cfg.threshold)
    scores = peaks[ys, xs]
    order = np.argsort(-scores, kind="stable")
    if cfg.max_keypoints > 0:
        order = order[: cfg.max_keypoints]
    return np.stack([xs[order], ys[order]], axis=1).astype(np.float32), scores[order].astype(np.float32)


# ----------------------------------------------------------------------------------------------
# The compiled encoder
# ----------------------------------------------------------------------------------------------


def _interior(info) -> tuple[slice, ...]:
    return tuple(slice(b, n - e) for (b, e), n in zip(info.padding, info.shape))


class SuperPoint:
    """The compiled SuperPoint encoder, one 1-core instance on each of `num_instances` AIPU cores.

    Device I/O is NHWC int8. Input `(1, 480, 640, 2)`, padded to `(1, 482, 672, 2)`; the image goes
    in channel 0 (the second channel's first-layer weights are zero, it lets the first convolution
    be dense-packed). Outputs: `(1, 60, 80, 65)` score logits (channels padded to 128) and
    `(1, 60, 80, 256)` descriptor map, told apart by their unpadded channel count.

    `detect(image, instance=k)` is safe to call from several threads as long as each thread uses
    its own instance; `detect_stream` does that for you.
    """

    def __init__(self, artifact: str | Path = ARTIFACT_DIR, *, num_instances: int = MAX_INSTANCES,
                 config: DetectorConfig | None = None):
        model_json = Path(artifact)
        if model_json.is_dir():
            model_json = model_json / "model.json"
        if not model_json.exists():
            raise FileNotFoundError(f"compiled model not found: {model_json} (run scripts/fetch_artifacts.sh)")
        if not 1 <= num_instances <= MAX_INSTANCES:
            raise ValueError(f"num_instances must be 1..{MAX_INSTANCES}, got {num_instances}")

        self.config = config or DetectorConfig()
        self._ctx = axr.Context()
        self._closed = False
        try:
            devices = self._ctx.list_devices()
            if not devices:
                raise RuntimeError("no Axelera device found (check `axdevice`)")
            self.model = self._ctx.load_model(str(model_json))
            self._in_info = self.model.inputs()[0]
            self._out_infos = list(self.model.outputs())
            _, self.height, self.width, _ = self._in_info.unpadded_shape
            self._scores_idx = self._output_index(SCORE_CHANNELS)
            self._desc_idx = self._output_index(DESC_DIM)

            # int8 input = round(gray / 255 / scale + zero_point): one multiply-add.
            self._in_gain = np.float32(1.0 / 255.0 / self._in_info.scale)
            self._in_zp = np.float32(self._in_info.zero_point)
            self._in_slice = _interior(self._in_info)[:3] + (0,)
            self._out_slices = [_interior(o) for o in self._out_infos]

            self._instances, self._in_bufs, self._out_bufs = [], [], []
            for _ in range(num_instances):
                conn = self._ctx.device_connect(devices[0], CORES_PER_INSTANCE)
                self._instances.append(conn.load_model_instance(
                    self.model, num_sub_devices=CORES_PER_INSTANCE, aipu_cores=CORES_PER_INSTANCE,
                    # double_buffer stays off: with it, `run` returns the result of an earlier frame.
                    double_buffer=False))
                self._in_bufs.append(np.full(self._in_info.shape, self._in_info.zero_point, np.int8))
                self._out_bufs.append([np.zeros(o.shape, o.dtype) for o in self._out_infos])
        except BaseException:
            self._ctx.release()
            self._closed = True
            raise

    # -- lifecycle -------------------------------------------------------------------------------

    def close(self) -> None:
        """Release the card. Always call this (or use `with`), or the cores stay reserved."""
        if not self._closed:
            self._closed = True
            self._ctx.release()

    def __enter__(self) -> "SuperPoint":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @property
    def num_instances(self) -> int:
        return len(self._instances)

    @property
    def size(self) -> tuple[int, int]:
        """(width, height) of the model frame."""
        return self.width, self.height

    def _output_index(self, channels: int) -> int:
        for i, info in enumerate(self._out_infos):
            if info.unpadded_shape[-1] == channels:
                return i
        raise RuntimeError(f"no output with {channels} channels; got {[tuple(o.unpadded_shape) for o in self._out_infos]}")

    # -- stages ----------------------------------------------------------------------------------

    def to_gray(self, image: np.ndarray) -> np.ndarray:
        """BGR or grayscale image of any size -> uint8 grayscale in the model frame (area resize)."""
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.shape[2] == 3 else image[:, :, 0]
        if image.shape != (self.height, self.width):
            image = cv2.resize(image, (self.width, self.height), interpolation=cv2.INTER_AREA)
        return image

    def preprocess(self, gray: np.ndarray, instance: int = 0) -> np.ndarray:
        """uint8 grayscale in the model frame -> the instance's padded int8 input buffer."""
        q = np.rint(gray.astype(np.float32) * self._in_gain + self._in_zp)
        buf = self._in_bufs[instance]
        buf[self._in_slice] = np.clip(q, -128, 127).astype(np.int8)
        return buf

    def run(self, instance: int = 0) -> list[np.ndarray]:
        """One blocking dispatch of the instance's input buffer. Returns its int8 output buffers."""
        self._instances[instance].run([self._in_bufs[instance]], self._out_bufs[instance])
        return self._out_bufs[instance]

    def postprocess(self, outputs: list[np.ndarray]) -> Features:
        """int8 device outputs -> heatmap, keypoints, scores and descriptors."""
        si, di = self._scores_idx, self._desc_idx
        s_info, d_info = self._out_infos[si], self._out_infos[di]
        logits = (outputs[si][self._out_slices[si]][0].astype(np.float32) - s_info.zero_point) * s_info.scale
        heatmap = heatmap_from_logits(logits)
        keypoints, scores = select_keypoints(heatmap, self.config)
        desc_q = outputs[di][self._out_slices[di]][0]
        if len(keypoints):
            descriptors = sample_descriptors(desc_q, d_info.scale, d_info.zero_point, keypoints)
        else:
            descriptors = np.zeros((0, DESC_DIM), np.float32)
        return Features(keypoints, scores, descriptors, heatmap)

    def detect(self, image: np.ndarray, instance: int = 0) -> Features:
        """BGR or grayscale image -> Features in the model frame, on one instance."""
        t0 = time.perf_counter()
        self.preprocess(self.to_gray(image), instance)
        feat = self.postprocess(self.run(instance))
        feat.detect_ms = (time.perf_counter() - t0) * 1e3
        return feat

    def detect_stream(self, images: Iterable[np.ndarray]) -> Iterator[Features]:
        """Detect on every image with all instances at once, yielding results in input order.

        One worker thread per instance; up to two frames per instance are in flight. The device
        call and most of the NumPy/OpenCV decode release the GIL, so the instances overlap.
        """
        n = self.num_instances
        free: Queue = Queue()
        for k in range(n):
            free.put(k)

        def work(image):
            k = free.get()
            try:
                return self.detect(image, k)
            finally:
                free.put(k)

        pending: deque = deque()
        with ThreadPoolExecutor(max_workers=n) as pool:
            try:
                for image in images:
                    pending.append(pool.submit(work, image))
                    if len(pending) >= 2 * n:
                        yield pending.popleft().result()
                while pending:
                    yield pending.popleft().result()
            finally:
                for f in pending:
                    f.cancel()


def load_model(artifact: str | Path | None = None, *, num_instances: int = MAX_INSTANCES,
               config: DetectorConfig | None = None) -> SuperPoint:
    """The compiled SuperPoint on the first Axelera device, one instance per AIPU core."""
    return SuperPoint(artifact or ARTIFACT_DIR, num_instances=num_instances, config=config)
