"""ViTPose-B (simple decoder) top-down human pose estimation, int8 on Metis.

One person box in, 17 keypoints out. The host cuts the person out of the frame with an affine crop
to 256x192 and runs the patch embedding; Metis runs the 12 ViT blocks and the final norm in one
dispatch; the host runs the simple head and decodes the heatmaps into keypoints.

    PoseModel          the compiled model plus its host stages: crop -> embed -> Metis -> head
    PoseModel.predict  one frame and a list of person boxes -> keypoints and scores per person

People are posed one after another at batch 1. NumPy and OpenCV only. See IMPLEMENTATION.md.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_ARTIFACT = HERE / "compiled_artifacts" / "vitpose_b_c4"

PIXEL_MEAN = np.array([0.485, 0.456, 0.406], np.float32)  # RGB mean/std the checkpoint was trained with
PIXEL_STD = np.array([0.229, 0.224, 0.225], np.float32)
NORMALIZE_FACTOR = 200.0  # box scale unit of the upstream crop
PADDING_FACTOR = 1.25  # the crop is 1.25x the person box
DARK_KERNEL = 11  # Gaussian size of the heatmap refinement

KEYPOINTS = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)  # fmt: skip
SKELETON = (
    (15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6),
    (5, 7), (6, 8), (7, 9), (8, 10), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6),
)  # fmt: skip

_NP_DTYPE = {"int8": np.int8, "float16": np.float16, "float32": np.float32}


# ---------------------------------------------------------------------------------------------
# Crop and keypoint decode (the upstream VitPose image processor, in NumPy + OpenCV)


def box_to_center_scale(box, input_w: int, input_h: int):
    """Box (x, y, w, h) -> (center, scale): the box grown to the input aspect ratio and padded 1.25x."""
    x, y, w, h = (float(v) for v in box[:4])
    aspect = input_w / input_h
    center = np.array([x + 0.5 * w, y + 0.5 * h], np.float32)
    if w > aspect * h:
        h = w / aspect
    elif w < aspect * h:
        w = h * aspect
    return center, np.array([w, h], np.float32) / NORMALIZE_FACTOR * PADDING_FACTOR


def warp_matrix(center, scale, input_w: int, input_h: int) -> np.ndarray:
    """The unbiased (UDP) affine from the frame onto the (input_h, input_w) crop."""
    roi = scale * NORMALIZE_FACTOR
    sx, sy = (input_w - 1.0) / roi[0], (input_h - 1.0) / roi[1]
    return np.array([[sx, 0.0, sx * (-center[0] + 0.5 * roi[0])],
                     [0.0, sy, sy * (-center[1] + 0.5 * roi[1])]], np.float32)  # fmt: skip


def dark_refine(coords: np.ndarray, heatmaps: np.ndarray) -> np.ndarray:
    """DARK sub-pixel refinement: one Newton step on the log of the smoothed heatmap."""
    k, h, w = heatmaps.shape
    radius = (DARK_KERNEL - 1) // 2
    smooth = np.stack([cv2.GaussianBlur(hm, (2 * radius + 1, 2 * radius + 1), 0.8, borderType=cv2.BORDER_REFLECT)
                       for hm in heatmaps])  # fmt: skip
    logs = np.pad(np.log(np.clip(smooth, 0.001, 50)), ((0, 0), (1, 1), (1, 1)), mode="edge")
    out = coords.copy()
    for j in range(k):
        x, y = int(coords[j, 0]) + 1, int(coords[j, 1]) + 1
        p = logs[j]
        dx = 0.5 * (p[y, x + 1] - p[y, x - 1])
        dy = 0.5 * (p[y + 1, x] - p[y - 1, x])
        dxx = p[y, x + 1] - 2 * p[y, x] + p[y, x - 1]
        dyy = p[y + 1, x] - 2 * p[y, x] + p[y - 1, x]
        dxy = 0.5 * (p[y + 1, x + 1] - p[y, x + 1] - p[y + 1, x] + 2 * p[y, x] - p[y, x - 1] - p[y - 1, x] + p[y - 1, x - 1])
        hess = np.array([[dxx, dxy], [dxy, dyy]]) + np.finfo(np.float32).eps * np.eye(2)
        out[j] -= np.linalg.inv(hess) @ np.array([dx, dy])
    return out


def decode(heatmaps: np.ndarray, box, input_w: int, input_h: int):
    """(17, 64, 48) heatmaps of one person + its box -> keypoints (17, 2) in frame pixels, scores (17,)."""
    k, h, w = heatmaps.shape
    flat = heatmaps.reshape(k, -1)
    idx = flat.argmax(1)
    scores = flat.max(1)
    coords = np.stack([idx % w, idx // w], 1).astype(np.float32)
    coords = dark_refine(coords, heatmaps)
    center, scale = box_to_center_scale(box, input_w, input_h)
    roi = scale * NORMALIZE_FACTOR
    xy = np.empty_like(coords)
    xy[:, 0] = coords[:, 0] * roi[0] / (w - 1.0) + center[0] - 0.5 * roi[0]
    xy[:, 1] = coords[:, 1] * roi[1] / (h - 1.0) + center[1] - 0.5 * roi[1]
    return xy, scores


# ---------------------------------------------------------------------------------------------
# int8 on Metis via axelera.runtime. The artifact directory is what scripts/fetch_artifacts.sh
# downloads: graph/model.json (the device graph), host_params.npz (patch embedding and head
# weights) and meta.json.


class PoseModel:
    """ViTPose-B: host crop + patch embed, the 12 ViT blocks + final norm on Metis, host head + decode."""

    def __init__(self, artifact_dir=DEFAULT_ARTIFACT) -> None:
        artifact_dir = Path(artifact_dir)
        model_json = artifact_dir / "graph" / "model.json"
        if not model_json.exists():
            raise FileNotFoundError(f"{model_json} not found: run scripts/fetch_artifacts.sh")
        meta = json.loads((artifact_dir / "meta.json").read_text())
        self.input_h, self.input_w = (int(v) for v in meta["input_hw"])
        self.grid = (int(meta["grid_h"]), int(meta["grid_w"]))
        self.hidden = int(meta["hidden"])
        self.cores = int(meta["shard"])

        with np.load(artifact_dir / "host_params.npz") as p:
            self.patch, gh, gw, self.pad, _, _ = (int(v) for v in p["embed_geometry"])
            self.embed_w = p["embed_weight"].astype(np.float32).T.copy()  # (C*P*P, hidden)
            self.embed_b = p["embed_bias"].astype(np.float32)
            self.embed_pos = p["embed_pos"].astype(np.float32).reshape(gh * gw, -1)
            self.head_taps = p["head_taps"].astype(np.float32).T.copy()  # (hidden, 17*9)
            self.head_bias = p["head_bias"].astype(np.float32)
            self.head_scale = int(p["head_geometry"][2])
        self.num_keypoints = self.head_bias.shape[0]

        spec = json.loads(model_json.read_text())["graphs"]["main"]
        (inp,), (out,) = spec["inputs"], spec["outputs"]
        self._tokens = np.zeros(tuple(inp["shape"]), _NP_DTYPE[inp["dtype"]])
        self._out = np.zeros(tuple(out["shape"]), _NP_DTYPE[out["dtype"]])

        from axelera.runtime import Context

        self.ctx = Context()
        devices = self.ctx.list_devices()
        if not devices:
            raise RuntimeError("no Metis device found (is the metis driver loaded?)")
        self.connection = self.ctx.device_connect(device=devices[0], num_sub_devices=self.cores)
        self._model = self.ctx.load_model(str(model_json))
        self.instance = self.connection.load_model_instance(self._model)

    # -- stages ----------------------------------------------------------------------------------

    def crop(self, frame_rgb: np.ndarray, box) -> np.ndarray:
        """Person box (x, y, w, h) -> the normalized (256, 192, 3) float32 crop."""
        center, scale = box_to_center_scale(box, self.input_w, self.input_h)
        m = warp_matrix(center, scale, self.input_w, self.input_h)
        crop = cv2.warpAffine(frame_rgb, m, (self.input_w, self.input_h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)  # fmt: skip
        return (crop.astype(np.float32) / 255.0 - PIXEL_MEAN) / PIXEL_STD

    def embed(self, crop: np.ndarray) -> None:
        """Patch embedding + position into the device input. The padding-2 patch conv only ever reads
        the top/left padding, so it is a shift, an im2col and one matmul."""
        (gh, gw), k, p = self.grid, self.patch, self.pad
        x = np.pad(crop, ((p, 0), (p, 0), (0, 0)))[: self.input_h, : self.input_w]
        cols = x.reshape(gh, k, gw, k, 3).transpose(0, 2, 4, 1, 3).reshape(gh * gw, 3 * k * k)
        tokens = cols @ self.embed_w + self.embed_b + self.embed_pos
        self._tokens.reshape(gh * gw, -1)[:] = tokens

    def dispatch(self) -> None:
        """One device call: the 12 ViT blocks and the final norm."""
        self.instance._run_graph(graph="main", inputs=[self._tokens], outputs=[self._out])

    def head(self) -> np.ndarray:
        """Device tokens -> (17, 64, 48) heatmaps. ReLU and the 3x3 conv's channel mix run at 16x12
        (a 768 -> 17*9 projection), then the 153 tap maps are upsampled 4x and shift-summed."""
        (gh, gw), k, s = self.grid, self.num_keypoints, self.head_scale
        x = np.maximum(self._out.reshape(gh * gw, -1).astype(np.float32), 0.0) @ self.head_taps
        taps = x.T.reshape(k * 9, gh, gw)
        up = np.stack([cv2.resize(t, (gw * s, gh * s), interpolation=cv2.INTER_LINEAR) for t in taps])
        up = np.pad(up.reshape(k, 9, gh * s, gw * s), ((0, 0), (0, 0), (1, 1), (1, 1)))
        hm = np.zeros((k, gh * s, gw * s), np.float32)
        for t in range(9):
            dy, dx = divmod(t, 3)
            hm += up[:, t, dy : dy + gh * s, dx : dx + gw * s]
        return hm + self.head_bias[:, None, None]

    # -- API -------------------------------------------------------------------------------------

    def heatmaps(self, frame_rgb: np.ndarray, box) -> np.ndarray:
        self.embed(self.crop(frame_rgb, box))
        self.dispatch()
        return self.head()

    def predict(self, frame_rgb: np.ndarray, boxes) -> list[tuple[np.ndarray, np.ndarray]]:
        """RGB frame + person boxes (x, y, w, h) -> [(keypoints (17, 2), scores (17,)), ...]."""
        return [decode(self.heatmaps(frame_rgb, b), b, self.input_w, self.input_h) for b in boxes]

    def release(self) -> None:
        if self.ctx is not None:
            self.ctx.release()
            self.ctx = None


def load_model(artifact_dir=None) -> PoseModel:
    """The compiled model; the path defaults to the gitignored compiled_artifacts/ folder that
    scripts/fetch_artifacts.sh fills."""
    return PoseModel(artifact_dir or DEFAULT_ARTIFACT)


def draw_pose(img_bgr: np.ndarray, keypoints: np.ndarray, scores: np.ndarray, threshold: float = 0.3) -> None:
    """Skeleton (green) and keypoints (red) above `threshold`, in place."""
    r = max(2, img_bgr.shape[1] // 300)
    for i, j in SKELETON:
        if scores[i] > threshold and scores[j] > threshold:
            cv2.line(img_bgr, tuple(np.round(keypoints[i]).astype(int)), tuple(np.round(keypoints[j]).astype(int)),
                     (0, 255, 0), r, cv2.LINE_AA)  # fmt: skip
    for (x, y), s in zip(keypoints, scores):
        if s > threshold:
            cv2.circle(img_bgr, (int(round(x)), int(round(y))), r + 1, (0, 0, 255), -1, cv2.LINE_AA)
