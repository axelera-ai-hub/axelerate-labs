#!/usr/bin/env python3
"""Detect SuperPoint keypoints in every frame of a video, an image folder or a camera feed, link
them into short tracks by descriptor matching, and write a video of the tracks over the frame
(optionally next to the keypoint confidence heatmap or the raw detections).

    python pipeline.py --input clip.mp4 --out tracks.mp4
    python pipeline.py --input frames/ --right heatmap --out tracks.mp4   # a folder of images
    python pipeline.py --camera 0 --show

Per frame: SuperPoint detects keypoints and 256-d descriptors (int8 on Metis, decoding on the host).
Each keypoint is then matched to the previous frame's keypoints by mutual nearest neighbour in
descriptor space, accepted if the L2 distance is below --match-threshold and the nearest neighbour
is clearly better than the second (--ratio). Matches that move more than --max-step px, or that do
not fit the frame-to-frame epipolar geometry (fundamental matrix, RANSAC), are dropped as outliers.
A matched keypoint continues its partner's track, an unmatched one starts a new track. Tracks
remember the last --history frames; those of at least --min-track points that reach the current
frame are drawn, coloured by length, at most one per --track-spacing px cell (the longest).

Frames are independent for the detector, so it runs one instance per AIPU core (--num-cores) and
keeps them all busy; tracking and drawing run in frame order on the main thread. The end-to-end
frame rate (decode, detect, track, draw) is printed at the end; with --show-fps it is also drawn.
"""

from __future__ import annotations

import os

# One BLAS thread: the tracker's descriptor product is small, and a multi-threaded BLAS competes
# for the CPU with the detector threads (end to end, it costs more than half the frame rate).
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import collections
from pathlib import Path
from queue import Queue
from threading import Thread
import time
from typing import Iterator

import cv2
import numpy as np

import model as superpoint

FONT = cv2.FONT_HERSHEY_SIMPLEX
HUD_BG = (0, 0, 0)
HUD_FG = (255, 255, 255)
HEAD = (255, 255, 255)  # dot on the newest point of a track
DETECTION = (0, 255, 0)
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".ppm", ".pgm", ".tif", ".tiff"}


def jet_palette(n: int) -> np.ndarray:
    """(n, 3) BGR colours from OpenCV's jet colormap, blue (index 0) to red (index n - 1). The dark
    ends of jet are left out so every colour stands out on a photo."""
    return cv2.applyColorMap(np.linspace(40, 225, n).round().astype(np.uint8)[:, None], cv2.COLORMAP_JET)[:, 0]


# ----------------------------------------------------------------------------------------------
# Tracking
# ----------------------------------------------------------------------------------------------


def match_descriptors(prev: np.ndarray, cur: np.ndarray, max_distance: float,
                      ratio: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Mutual nearest neighbours between two sets of unit descriptors whose L2 distance is below
    `max_distance` and, if `ratio` < 1, below `ratio` times the distance to the second-nearest
    neighbour in `cur` (Lowe's ratio test). Returns index pairs (into prev, into cur)."""
    if len(prev) == 0 or len(cur) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    similarity = prev @ cur.T  # for unit vectors, |a - b|^2 = 2 - 2 a.b
    best_cur = similarity.argmax(axis=1)
    best_prev = similarity.argmax(axis=0)
    i = np.arange(len(prev))
    mutual = best_prev[best_cur] == i
    best = similarity[i, best_cur]
    distance = np.sqrt(np.maximum(2.0 - 2.0 * best, 0.0))
    ok = mutual & (distance < max_distance)
    if ratio < 1.0 and similarity.shape[1] > 1:
        second = np.partition(similarity, -2, axis=1)[:, -2]
        second_distance = np.sqrt(np.maximum(2.0 - 2.0 * second, 0.0))
        ok &= distance < ratio * second_distance
    return i[ok], best_cur[ok]


def geometric_inliers(p_prev: np.ndarray, p_cur: np.ndarray, max_step: float, ransac_px: float) -> np.ndarray:
    """Which matches are plausible: moved at most `max_step` px, and (with at least 8 of those and
    `ransac_px` > 0) fit one fundamental matrix to within `ransac_px` px, by RANSAC. A boolean mask."""
    keep = np.linalg.norm(p_cur - p_prev, axis=1) <= max_step
    if ransac_px > 0 and keep.sum() >= 8:
        idx = np.flatnonzero(keep)
        _, mask = cv2.findFundamentalMat(p_prev[idx], p_cur[idx], cv2.FM_RANSAC, ransac_px, 0.999)
        if mask is not None:
            keep[idx[mask.ravel() == 0]] = False
    return keep


class KeypointTracks:
    """Short keypoint tracks, linked frame to frame by descriptor matching.

    Every keypoint carries a track id. A keypoint matched to one of the previous frame's keypoints
    inherits its id; any other gets a new id. A track therefore never has gaps: it ends the first
    frame it is not matched. The last `history` frames' keypoints and ids are kept for drawing.
    """

    def __init__(self, history: int = 5, match_threshold: float = 0.7, ratio: float = 0.9,
                 max_step: float = 40.0, ransac_px: float = 1.0):
        if history < 2:
            raise ValueError("history must be at least 2 frames")
        self.history = history
        self.match_threshold = match_threshold
        self.ratio = ratio
        self.max_step = max_step
        self.ransac_px = ransac_px
        self.frames: collections.deque = collections.deque(maxlen=history)  # (keypoints, ids) per frame
        self._prev_desc = np.zeros((0, superpoint.DESC_DIM), np.float32)
        self._next_id = 0
        self.matches = 0  # matched keypoints in the last update

    def update(self, keypoints: np.ndarray, descriptors: np.ndarray) -> None:
        """Add one frame's (N, 2) keypoints and (N, 256) unit descriptors."""
        ids = np.empty(len(keypoints), np.int64)
        matched = np.zeros(len(keypoints), bool)
        self.matches = 0
        if self.frames:
            prev_pts, prev_ids = self.frames[-1]
            i_prev, i_cur = match_descriptors(self._prev_desc, descriptors, self.match_threshold, self.ratio)
            ok = geometric_inliers(prev_pts[i_prev], keypoints[i_cur], self.max_step, self.ransac_px)
            i_prev, i_cur = i_prev[ok], i_cur[ok]
            ids[i_cur] = prev_ids[i_prev]
            matched[i_cur] = True
            self.matches = len(i_cur)
        fresh = np.flatnonzero(~matched)
        ids[fresh] = np.arange(self._next_id, self._next_id + len(fresh))
        self._next_id += len(fresh)
        self.frames.append((keypoints, ids))
        self._prev_desc = descriptors

    def current(self, min_length: int) -> tuple[np.ndarray, np.ndarray]:
        """The tracks that reach the current frame with at least `min_length` points.

        Returns (paths, lengths): paths is (M, history, 2), oldest frame first, NaN where a track
        had no point yet (its last `length` entries are its points); lengths is (M,)."""
        if not self.frames:
            return np.zeros((0, self.history, 2), np.float32), np.zeros(0, np.int64)
        cur_pts, cur_ids = self.frames[-1]
        path = np.full((len(cur_ids), self.history, 2), np.nan, np.float32)
        path[:, -1] = cur_pts
        frames = list(self.frames)
        offset = self.history - len(frames)
        for f, (pts, ids) in enumerate(frames[:-1]):
            if len(ids) == 0:
                continue
            order = np.argsort(ids)
            pos = np.searchsorted(ids, cur_ids, sorter=order).clip(0, len(ids) - 1)
            hit = ids[order[pos]] == cur_ids
            path[hit, offset + f] = pts[order[pos[hit]]]
        length = (~np.isnan(path[:, :, 0])).sum(axis=1)
        keep = length >= min_length
        return path[keep], length[keep]


def thin_tracks(paths: np.ndarray, lengths: np.ndarray, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """At most one track per `spacing` x `spacing` px cell of the current frame: the longest. Keeps
    the drawing readable where keypoints are dense. `spacing` <= 0 keeps every track."""
    if spacing <= 0 or len(paths) == 0:
        return paths, lengths
    cell = np.floor(paths[:, -1] / spacing).astype(np.int64)
    key = cell[:, 0] * 1_000_003 + cell[:, 1]
    order = np.lexsort((-lengths, key))  # by cell, longest first within a cell
    first = np.ones(len(order), bool)
    first[1:] = key[order[1:]] != key[order[:-1]]
    keep = np.sort(order[first])
    return paths[keep], lengths[keep]


def draw_tracks(canvas: np.ndarray, paths: np.ndarray, lengths: np.ndarray, min_length: int, max_length: int,
                scale: float = 1.0) -> None:
    """One polyline per track, coloured by its length (blue: `min_length` points, red:
    `max_length`), with a dot on its newest point. `scale` maps model-frame px to canvas px."""
    if len(paths) == 0:
        return
    palette = jet_palette(max_length - min_length + 1)
    s = canvas.shape[0] / 480
    thick, radius = max(1, round(1.5 * s)), max(2, round(2 * s))
    xy = np.round(np.nan_to_num(paths) * scale * 16).astype(np.int32)  # 4 fractional bits
    for n in np.unique(lengths):  # longest last, on top
        sel = lengths == n
        colour = tuple(int(c) for c in palette[n - min_length])
        cv2.polylines(canvas, list(xy[sel, -n:]), False, colour, thick, cv2.LINE_AA, shift=4)
    for x, y in xy[:, -1].tolist():
        cv2.circle(canvas, (x, y), radius * 16, HEAD, -1, cv2.LINE_AA, shift=4)


# ----------------------------------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------------------------------

_HEAT_LUT = cv2.applyColorMap(np.arange(256, dtype=np.uint8)[:, None], cv2.COLORMAP_INFERNO).reshape(256, 1, 3)


def heatmap_panel(heatmap: np.ndarray) -> np.ndarray:
    """The detector's per-pixel keypoint confidence on a log scale (1e-3 .. 1), inferno colormap.
    Each peak is widened to 3x3 px so it stays visible when the video is scaled down."""
    log_conf = cv2.log(np.maximum(heatmap, np.float32(1e-3)))  # -6.9 .. 0
    level = cv2.convertScaleAbs(log_conf, alpha=255.0 / 6.9078, beta=255.0)
    level = cv2.dilate(level, np.ones((3, 3), np.uint8))
    return cv2.LUT(cv2.cvtColor(level, cv2.COLOR_GRAY2BGR), _HEAT_LUT)


def label(img: np.ndarray, text: str) -> None:
    """A caption on a solid box, bottom left."""
    s = img.shape[0] / 480
    fs, th = 0.75 * s, max(1, round(2 * s))
    (tw, tht), base = cv2.getTextSize(text, FONT, fs, th)
    pad = round(6 * s)
    y1 = img.shape[0]
    cv2.rectangle(img, (0, y1 - tht - base - 2 * pad), (tw + 2 * pad, y1), HUD_BG, -1)
    cv2.putText(img, text, (pad, y1 - base - pad), FONT, fs, HUD_FG, th, cv2.LINE_AA)


def draw_hud(img: np.ndarray, lines: list[str]) -> None:
    """Text lines on a solid box, top left."""
    s = img.shape[0] / 480
    fs, th, row = 0.75 * s, max(1, round(2 * s)), round(30 * s)
    width = max(cv2.getTextSize(t, FONT, fs, th)[0][0] for t in lines) + round(20 * s)
    cv2.rectangle(img, (0, 0), (width, round(10 * s) + row * len(lines)), HUD_BG, -1)
    for i, t in enumerate(lines):
        cv2.putText(img, t, (round(10 * s), row * (i + 1) - round(2 * s)), FONT, fs, HUD_FG, th, cv2.LINE_AA)


def length_legend(img: np.ndarray, min_length: int, max_length: int) -> None:
    """Colour key for track length, bottom right, on a solid box."""
    s = img.shape[0] / 480
    fs, th = 0.65 * s, max(1, round(2 * s))
    palette = jet_palette(max_length - min_length + 1)
    sw, pad = round(30 * s), round(8 * s)
    title = "track length (frames)"
    tw = cv2.getTextSize(title, FONT, fs, th)[0][0]
    box_w = max(tw, len(palette) * sw) + 2 * pad
    box_h = round(62 * s)
    x0, y0 = img.shape[1] - box_w, img.shape[0] - box_h
    cv2.rectangle(img, (x0, y0), (img.shape[1], img.shape[0]), HUD_BG, -1)
    cv2.putText(img, title, (x0 + pad, y0 + round(22 * s)), FONT, fs, HUD_FG, th, cv2.LINE_AA)
    for k, colour in enumerate(palette):
        x = x0 + pad + k * sw
        cv2.rectangle(img, (x, y0 + round(30 * s)), (x + sw - 2, img.shape[0] - pad), tuple(int(c) for c in colour), -1)
        cv2.putText(img, str(min_length + k), (x + round(9 * s), img.shape[0] - pad - round(6 * s)),
                    FONT, 0.55 * s, (0, 0, 0), max(1, round(1.5 * s)), cv2.LINE_AA)


# ----------------------------------------------------------------------------------------------
# Input and output
# ----------------------------------------------------------------------------------------------


def frames_from(args, stop: list[bool]) -> Iterator[np.ndarray]:
    """BGR frames from --input (video file or image folder) or --camera, every --skip-th frame."""
    n = 0
    if args.input and Path(args.input).is_dir():
        files = sorted(p for p in Path(args.input).iterdir() if p.suffix.lower() in IMAGE_EXTS)
        for p in files[:: args.skip]:
            if stop[0] or (args.n_frames and n >= args.n_frames):
                return
            img = cv2.imread(str(p))
            if img is None:
                raise SystemExit(f"cannot read image {p}")
            n += 1
            yield img
        return
    cap = cv2.VideoCapture(args.input if args.input else args.camera)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.input or f'camera {args.camera}'}")
    try:
        i = 0
        while not stop[0] and not (args.n_frames and n >= args.n_frames):
            ok, frame = cap.read()
            if not ok:
                return
            if i % args.skip == 0:
                n += 1
                yield frame
            i += 1
    finally:
        cap.release()


def input_fps(args) -> float:
    if args.input and Path(args.input).is_file():
        cap = cv2.VideoCapture(args.input)
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        if fps and fps > 0:
            return fps / args.skip
    return 30.0


class VideoWriterThread:
    """cv2.VideoWriter on a background thread, so encoding overlaps the next frame's work."""

    def __init__(self, path: str, fps: float, size: tuple[int, int]):
        self._writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not self._writer.isOpened():
            raise SystemExit(f"cannot write {path}")
        self._queue: Queue = Queue(maxsize=8)
        self._thread = Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while (frame := self._queue.get()) is not None:
            self._writer.write(frame)

    def write(self, frame: np.ndarray) -> None:
        self._queue.put(frame)

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join()
        self._writer.release()


def with_frames(sp: superpoint.SuperPoint, frames: Iterator[np.ndarray]):
    """(frame, Features) in frame order, detected on all of the model's instances."""
    pending: collections.deque = collections.deque()

    def remember():
        for f in frames:
            pending.append(f)
            yield f

    for feat in sp.detect_stream(remember()):
        yield pending.popleft(), feat


# ----------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", help="video file, or a folder of images (read in sorted order)")
    src.add_argument("--camera", type=int, help="camera index (cv2.VideoCapture)")
    p.add_argument("--model", default=None, help="compiled SuperPoint (default: compiled_artifacts/superpoint_c1)")
    p.add_argument("--width", type=int, default=640, help="model input width; must match the compiled model (default: 640)")
    p.add_argument("--height", type=int, default=480, help="model input height; must match the compiled model (default: 480)")
    p.add_argument("--num-cores", type=int, default=superpoint.MAX_INSTANCES,
                   help="AIPU cores for the detector, one 1-core instance each (1-4, default: 4)")
    p.add_argument("--nms-radius", type=int, default=4, help="keypoint non-maximum suppression radius in px (default: 4)")
    p.add_argument("--keypoint-threshold", type=float, default=0.005,
                   help="minimum keypoint confidence (default: 0.005)")
    p.add_argument("--max-keypoints", type=int, default=0,
                   help="keep at most this many keypoints per frame, highest confidence first; 0 keeps all (default: 0)")
    p.add_argument("--match-threshold", type=float, default=0.7,
                   help="maximum L2 distance between matched descriptors (default: 0.7)")
    p.add_argument("--ratio", type=float, default=0.9,
                   help="ratio test: nearest descriptor distance below this times the second nearest; 1 disables (default: 0.9)")
    p.add_argument("--max-step", type=float, default=40.0,
                   help="drop matches that move more than this many px between frames, model frame (default: 40)")
    p.add_argument("--ransac-px", type=float, default=1.0,
                   help="drop matches farther than this many px from the epipolar geometry fitted by RANSAC; 0 disables (default: 1)")
    p.add_argument("--history", type=int, default=5, help="frames a track remembers, its maximum drawn length (default: 5)")
    p.add_argument("--min-track", type=int, default=3, help="draw tracks of at least this many points (default: 3)")
    p.add_argument("--track-spacing", type=float, default=12.0,
                   help="draw at most one track per cell of this many px, model frame; 0 draws all (default: 12)")
    p.add_argument("--display-height", type=int, default=720,
                   help="height of the drawn view in px; the width follows the model aspect (default: 720)")
    p.add_argument("--right", choices=["none", "heatmap", "detections"], default="none",
                   help="second panel next to the tracks: none, keypoint confidence heatmap, or the raw detections (default: none)")
    p.add_argument("--show-fps", action="store_true", help="draw the end-to-end frame rate in the overlay")
    p.add_argument("--skip", type=int, default=1, help="use every N-th frame of the input (default: 1)")
    p.add_argument("--n-frames", type=int, default=None, help="stop after this many frames")
    p.add_argument("--out", default=None, help="annotated output video (.mp4)")
    p.add_argument("--show", action="store_true", help="display the annotated frames in a window (q quits)")
    args = p.parse_args(argv)

    if args.input is not None:
        path = Path(args.input)
        if not path.exists():
            p.error(f"--input {args.input} does not exist")
        if path.is_dir() and not any(q.suffix.lower() in IMAGE_EXTS for q in path.iterdir()):
            p.error(f"--input folder {args.input} holds no images ({', '.join(sorted(IMAGE_EXTS))})")
    if args.camera is not None and args.camera < 0:
        p.error("--camera must be >= 0")
    if args.width <= 0 or args.height <= 0:
        p.error("--width and --height must be positive")
    if not 1 <= args.num_cores <= superpoint.MAX_INSTANCES:
        p.error(f"--num-cores must be 1..{superpoint.MAX_INSTANCES}")
    if args.nms_radius < 1:
        p.error("--nms-radius must be >= 1")
    if not 0.0 <= args.keypoint_threshold < 1.0:
        p.error("--keypoint-threshold must be in [0, 1)")
    if args.max_keypoints < 0:
        p.error("--max-keypoints must be >= 0")
    if not 0.0 < args.match_threshold <= 2.0:
        p.error("--match-threshold must be in (0, 2] (unit descriptors are at most 2 apart)")
    if not 0.0 < args.ratio <= 1.0:
        p.error("--ratio must be in (0, 1]")
    if args.max_step <= 0:
        p.error("--max-step must be > 0")
    if args.ransac_px < 0:
        p.error("--ransac-px must be >= 0")
    if args.track_spacing < 0:
        p.error("--track-spacing must be >= 0")
    if args.display_height < 120:
        p.error("--display-height must be >= 120")
    if args.history < 2:
        p.error("--history must be >= 2")
    if not 2 <= args.min_track <= args.history:
        p.error("--min-track must be in [2, --history]")
    if args.skip < 1:
        p.error("--skip must be >= 1")
    if args.n_frames is not None and args.n_frames < 1:
        p.error("--n-frames must be >= 1")
    if args.out is not None:
        if Path(args.out).suffix.lower() != ".mp4":
            p.error("--out must be an .mp4 file")
        if not Path(args.out).resolve().parent.is_dir():
            p.error(f"--out folder {Path(args.out).resolve().parent} does not exist")
    if not args.out and not args.show:
        p.error("nothing to do: give --out and/or --show")
    return args


def main() -> None:
    args = parse_args()
    cfg = superpoint.DetectorConfig(threshold=args.keypoint_threshold, nms_radius=args.nms_radius,
                                    max_keypoints=args.max_keypoints)
    sp = superpoint.load_model(args.model, num_instances=args.num_cores, config=cfg)
    try:
        if sp.size != (args.width, args.height):
            raise SystemExit(f"--width/--height {args.width}x{args.height} do not match the compiled model "
                             f"({sp.size[0]}x{sp.size[1]})")
        run(args, sp)
    finally:
        sp.close()


def run(args, sp: superpoint.SuperPoint) -> None:
    title = f"SuperPoint int8, {sp.num_instances} AIPU core{'s' if sp.num_instances > 1 else ''}"
    tracker = KeypointTracks(args.history, args.match_threshold, args.ratio, args.max_step, args.ransac_px)
    scale = args.display_height / sp.size[1]
    view_size = (round(sp.size[0] * scale), args.display_height)
    stop = [False]
    writer = None
    done_at: collections.deque = collections.deque(maxlen=30)
    stats = collections.defaultdict(list)
    t_start = time.perf_counter()
    try:
        for frame, feat in with_frames(sp, frames_from(args, stop)):
            tracker.update(feat.keypoints, feat.descriptors)
            paths, lengths = tracker.current(args.min_track)
            n_tracks = len(paths)
            paths, lengths = thin_tracks(paths, lengths, args.track_spacing)

            # The view is the frame resized to the model aspect (as the model saw it), at --display-height.
            if frame.shape[1::-1] == view_size:
                base = frame
            else:
                interp = cv2.INTER_AREA if frame.shape[0] > view_size[1] else cv2.INTER_LINEAR
                base = cv2.resize(frame, view_size, interpolation=interp)
            left = base.copy()
            draw_tracks(left, paths, lengths, args.min_track, args.history, scale)
            length_legend(left, args.min_track, args.history)
            if args.right == "none":
                canvas = left
            else:
                label(left, "Keypoint tracks")
                if args.right == "heatmap":
                    right = cv2.resize(heatmap_panel(feat.heatmap), view_size, interpolation=cv2.INTER_NEAREST)
                    label(right, "Keypoint confidence")
                else:
                    right = base.copy()
                    r = max(2, round(2 * scale))
                    for x, y in np.round(feat.keypoints * scale).astype(int):
                        cv2.circle(right, (int(x), int(y)), r, DETECTION, -1, cv2.LINE_AA)
                    label(right, "Detections")
                canvas = np.hstack([left, right])
                cv2.line(canvas, (left.shape[1], 0), (left.shape[1], canvas.shape[0]), (70, 70, 70), 1)

            done_at.append(time.perf_counter())
            hud = [title, f"{len(feat)} keypoints, {n_tracks} tracks"]
            if args.show_fps:
                fps = (len(done_at) - 1) / (done_at[-1] - done_at[0]) if len(done_at) > 1 else 0.0
                hud.insert(1, f"{fps:.0f} FPS end to end (host + device)")
            draw_hud(canvas, hud)
            stats["detect_ms"].append(feat.detect_ms)
            stats["keypoints"].append(len(feat))
            stats["tracks"].append(n_tracks)

            if args.out:
                if writer is None:
                    writer = VideoWriterThread(args.out, input_fps(args), canvas.shape[1::-1])
                writer.write(canvas)
            if args.show:
                cv2.imshow("SuperPoint tracks", canvas)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    stop[0] = True
                    break
    finally:
        if writer is not None:
            writer.close()
        if args.show:
            cv2.destroyAllWindows()
    n = len(stats["keypoints"])
    if n:
        elapsed = time.perf_counter() - t_start
        print(f"{n} frames, {title}: {n / elapsed:.1f} FPS end to end; detect {np.median(stats['detect_ms']):.1f} ms, "
              f"{np.median(stats['keypoints']):.0f} keypoints, {np.median(stats['tracks']):.0f} tracks (medians)")
    if args.out:
        print(f"wrote {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()
