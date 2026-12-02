#!/usr/bin/env python3
"""Human pose on a video or a camera: person boxes per frame, 17 keypoints per person, an
annotated video.

    python pipeline.py --video dance.mp4 --out dance_pose.mp4
    python pipeline.py --camera 0 --show

ViTPose is top-down, so every frame first goes through a person detector on the host CPU
(RT-DETR R50, `PekingU/rtdetr_r50vd_coco_o365`, Apache-2.0). The largest `--max-people` people are
then cropped, posed on Metis one after another, and drawn. The HUD shows the pose rate: crop, embed, Metis, head and
decode for every person in the frame. The whole frame rate, which includes the CPU detector, is
printed at the end.
"""

from __future__ import annotations

import argparse
import time

import cv2
import numpy as np

import model as vp

DETECTOR = "PekingU/rtdetr_r50vd_coco_o365"


class PersonDetector:
    """RT-DETR on the host CPU: one RGB frame -> person boxes (x, y, w, h), largest first."""

    def __init__(self, threshold: float = 0.5):
        import torch
        from transformers import AutoProcessor, RTDetrForObjectDetection

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(DETECTOR)
        self.model = RTDetrForObjectDetection.from_pretrained(DETECTOR).eval()
        self.threshold = threshold

    def __call__(self, frame_rgb: np.ndarray) -> list[list[float]]:
        inputs = self.processor(images=frame_rgb, return_tensors="pt")
        with self.torch.no_grad():
            outputs = self.model(**inputs)
        h, w = frame_rgb.shape[:2]
        r = self.processor.post_process_object_detection(outputs, target_sizes=[(h, w)], threshold=self.threshold)[0]
        boxes = [[x0, y0, x1 - x0, y1 - y0] for (x0, y0, x1, y1), label in zip(r["boxes"].tolist(), r["labels"].tolist())
                 if label == 0]  # fmt: skip
        return sorted(boxes, key=lambda b: -b[2] * b[3])


def draw_hud(img, lines):
    """White text on a black box, readable on any background."""
    width = max(cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0][0] for s in lines)
    cv2.rectangle(img, (6, 6), (18 + width, 14 + 30 * len(lines)), (0, 0, 0), -1)
    for i, s in enumerate(lines):
        cv2.putText(img, s, (12, 32 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--artifact-dir", default=None, help="compiled model (default: compiled_artifacts/vitpose_b_c4)")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", help="video file")
    src.add_argument("--camera", type=int, help="camera index (cv2.VideoCapture)")
    p.add_argument("--max-people", type=int, default=8, help="pose at most this many people per frame")
    p.add_argument("--det-threshold", type=float, default=0.5, help="min person detection score")
    p.add_argument("--threshold", type=float, default=0.3, help="min keypoint score to draw")
    p.add_argument("--n-frames", type=int, default=None, help="stop after this many frames")
    p.add_argument("--out", default=None, help="annotated output video (.mp4)")
    p.add_argument("--show", action="store_true", help="display the annotated frames in a window (q quits)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cap = cv2.VideoCapture(args.video if args.video else args.camera)
    if not cap.isOpened():
        raise SystemExit(f"could not open {args.video or f'camera {args.camera}'}")
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    detector = PersonDetector(args.det_threshold)
    pose = vp.load_model(args.artifact_dir)
    label = f"ViTPose-B int8 Metis, {pose.cores} cores"
    writer = None
    pose_fps, frame_fps, people = [], [], []
    try:
        n = 0
        while args.n_frames is None or n < args.n_frames:
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.perf_counter()
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            boxes = detector(rgb)[: args.max_people]
            t1 = time.perf_counter()
            results = pose.predict(rgb, boxes)
            t2 = time.perf_counter()
            for kp, sc in results:
                vp.draw_pose(frame, kp, sc, args.threshold)
            if boxes:
                pose_fps.append(len(boxes) / (t2 - t1))
            frame_fps.append(1.0 / (t2 - t0))
            people.append(len(boxes))
            draw_hud(frame, [label, f"{len(boxes)} people   pose {np.mean(pose_fps or [0]):5.1f} people/s"])
            if args.out:
                if writer is None:
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))
                writer.write(frame)
            if args.show:
                cv2.imshow("ViTPose", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            n += 1
    finally:
        pose.release()
        cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()
    if frame_fps:
        print(f"{n} frames, {np.mean(people):.1f} people per frame: pose {np.mean(pose_fps or [0]):.1f} people/s, "
              f"frame {np.mean(frame_fps):.1f} FPS (person detector included)")
    if args.out:
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
