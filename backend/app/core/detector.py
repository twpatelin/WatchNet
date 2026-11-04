"""
WatchNet — Core detection engine.
Uses YOLOv8 (via Ultralytics) to detect objects in video frames.
Ultralytics downloads yolov8n.pt automatically on first use.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

log = logging.getLogger("watchnet.detector")

_model_lock = threading.Lock()
_model = None  # lazy-loaded singleton

_NON_PERSON_CONFUSERS = frozenset({
    "bed", "couch", "umbrella", "suitcase", "tie",
    "dining table", "chair", "refrigerator", "bench", "pizza",
})


@dataclass
class Detection:
    label: str
    confidence: float
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 pixel coords


def _iou_xyxy(box1: tuple[float, float, float, float], box2: tuple[float, float, float, float]) -> float:
    xa = max(box1[0], box2[0])
    ya = max(box1[1], box2[1])
    xb = min(box1[2], box2[2])
    yb = min(box1[3], box2[3])
    inter = max(0.0, xb - xa) * max(0.0, yb - ya)
    a1 = max(1e-5, (box1[2] - box1[0]) * (box1[3] - box1[1]))
    a2 = max(1e-5, (box2[2] - box2[0]) * (box2[3] - box2[1]))
    return inter / max(1e-5, a1 + a2 - inter)


def enhance_low_light_frame(frame_bgr: np.ndarray, brightness_threshold: float = 75.0) -> np.ndarray:
    """
    Applies gentle CLAHE luminance normalization only on dim/low-light frames so
    people in shadowed corridors remain visible without altering normal lighting.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return frame_bgr
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    if float(np.mean(gray)) >= brightness_threshold:
        return frame_bgr
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_eq = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(l_ch)
    return cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def _load_model():
    global _model
    if _model is not None:
        return _model
    with _model_lock:
        if _model is not None:
            return _model
        try:
            from ultralytics import YOLO
            from ..config import get_settings
            model_name = get_settings().yolo_model
            _model = YOLO(model_name)
            log.info("YOLOv8 model loaded: %s", model_name)
        except Exception as e:
            log.error("Failed to load YOLO model: %s", e)
            raise
    return _model


def detect_frame(
    frame_bgr: np.ndarray,
    conf: float = 0.35,
    imgsz: int = 480,
    classes: Optional[list[int]] = None,
) -> list[Detection]:
    """
    Run YOLOv8 inference on a single BGR frame.
    Supports low-light luminance normalization, resolution scaling (imgsz),
    and class filtering (classes).
    Returns a list of Detection objects.
    """
    try:
        model = _load_model()
        work_frame = enhance_low_light_frame(frame_bgr)
        predict_kwargs = {"conf": conf, "imgsz": imgsz, "verbose": False}
        if classes is not None:
            predict_kwargs["classes"] = classes
        results = model.predict(work_frame, **predict_kwargs)
        detections: list[Detection] = []
        for r in results:
            for box in r.boxes:
                label = r.names[int(box.cls[0])]
                confidence = float(box.conf[0])
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
                detections.append(Detection(label=label, confidence=confidence, bbox=(x1, y1, x2, y2)))
        return detections
    except Exception as e:
        log.warning("Detection failed on frame: %s", e)
        return []


def detect_persons_smart(
    frame_bgr: np.ndarray,
    conf: float = 0.30,
    imgsz: int = 640,
    try_sideways_fallback: bool = False,
    tracker_state: Optional[dict] = None,
) -> list[Detection]:
    """
    Accurate, false-positive-resistant person detector for WatchNet live streams:
      - Enhances dim scenes automatically with gentle CLAHE.
      - Runs full COCO prediction so competing labels (bed, umbrella, tie, etc.)
        suppress textured mattress/furniture false positives on overlapping boxes.
      - Verifies huge close-up blobs (>40% frame area) with YOLOv8-Pose keypoints
        before accepting as a human subject.
      - Supports distant/smaller figures (>= 16x28 px) and sitting postures.
      - Optional rotated-frame fallback for unrotated sideways phone cameras.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return []
    h_img, w_img = frame_bgr.shape[:2]
    try:
        model = _load_model()
        work = enhance_low_light_frame(frame_bgr)
        res = model.predict(work, conf=conf, imgsz=imgsz, verbose=False)[0]

        person_cands: list[tuple[float, tuple[float, float, float, float]]] = []
        confusers: list[tuple[str, float, tuple[float, float, float, float]]] = []
        other_objects: list[Detection] = []

        if res.boxes is not None:
            for box in res.boxes:
                lbl = res.names[int(box.cls[0])].lower()
                c = float(box.conf[0])
                bbox = tuple(float(v) for v in box.xyxy[0])
                if lbl == "person":
                    person_cands.append((c, bbox))
                else:
                    if lbl in _NON_PERSON_CONFUSERS:
                        confusers.append((lbl, c, bbox))
                    other_objects.append(Detection(label=lbl, confidence=c, bbox=bbox))

        pose_cache = None

        def _get_pose_kpts_for_box(target_bbox: tuple[float, float, float, float]) -> int:
            nonlocal pose_cache
            if pose_cache is None:
                from .threat_engine import get_pose_model
                pm = get_pose_model()
                if pm is not None:
                    pose_cache = pm.predict(work, conf=0.25, imgsz=480, verbose=False)[0]
            if pose_cache is not None and pose_cache.boxes is not None and pose_cache.keypoints is not None:
                best_kpts = 0
                for pi, pb in enumerate(pose_cache.boxes.xyxy.cpu().numpy()):
                    if _iou_xyxy(target_bbox, tuple(pb)) > 0.30:
                        k_c = pose_cache.keypoints.conf[pi].cpu().numpy() if pose_cache.keypoints.conf is not None else []
                        cnt = int(sum(1 for kc in k_c if float(kc) > 0.25))
                        best_kpts = max(best_kpts, cnt)
                return best_kpts
            return -1

        verified_persons: list[Detection] = []
        for c, bbox in person_cands:
            bw = bbox[2] - bbox[0]
            bh = bbox[3] - bbox[1]
            aspect = bw / max(bh, 1.0)
            area_frac = (bw * bh) / max(1.0, float(w_img * h_img))

            if bw < 16 or bh < 24 or aspect < 0.16 or aspect > 3.20:
                continue

            # Reject textures strongly claimed by furniture / household objects,
            # EXCEPT preserve real people sitting/falling near bed/couch/chair if pose confirms human keypoints.
            suppressed = False
            for n_lbl, nc, nb in confusers:
                if _iou_xyxy(bbox, nb) >= 0.55 and nc >= c * 0.70:
                    if n_lbl in ("bed", "couch", "chair", "bench", "dining table") and _get_pose_kpts_for_box(bbox) >= 5:
                        continue
                    suppressed = True
                    break
            if suppressed:
                continue

            # Huge close-up blob: require real human skeleton keypoints to block mattresses/walls
            if area_frac > 0.42:
                valid_kpts = _get_pose_kpts_for_box(bbox)
                if 0 <= valid_kpts < 5:
                    continue

            verified_persons.append(Detection(label="person", confidence=c, bbox=bbox))

        # Sideways phone camera fallback (CAM-01 when device orientation wasn't rotated manually)
        if try_sideways_fallback and not any(d.confidence >= 0.45 for d in verified_persons):
            rot_cycle = 0
            if tracker_state is not None:
                rot_cycle = int(tracker_state.get("sideways_probe_idx", 0))
                tracker_state["sideways_probe_idx"] = rot_cycle + 1
            use_cw = (rot_cycle % 2 == 0)
            rot_flag = cv2.ROTATE_90_CLOCKWISE if use_cw else cv2.ROTATE_90_COUNTERCLOCKWISE
            w_rot = cv2.rotate(work, rot_flag)
            res_rot = model.predict(w_rot, conf=max(0.35, conf), imgsz=480, classes=[0], verbose=False)[0]
            rot_dets: list[Detection] = []
            if res_rot.boxes is not None:
                for box in res_rot.boxes:
                    c = float(box.conf[0])
                    if c < 0.42:
                        continue
                    rx1, ry1, rx2, ry2 = [float(v) for v in box.xyxy[0]]
                    if use_cw:
                        ox1 = max(0.0, ry1)
                        ox2 = min(float(w_img), ry2)
                        oy1 = max(0.0, float(h_img) - rx2)
                        oy2 = min(float(h_img), float(h_img) - rx1)
                    else:
                        ox1 = max(0.0, float(w_img) - ry2)
                        ox2 = min(float(w_img), float(w_img) - ry1)
                        oy1 = max(0.0, rx1)
                        oy2 = min(float(h_img), rx2)
                    if (ox2 - ox1) >= 16 and (oy2 - oy1) >= 24:
                        rot_dets.append(Detection(label="person", confidence=c, bbox=(ox1, oy1, ox2, oy2)))
            if rot_dets:
                best_up = max((d.confidence for d in verified_persons), default=0.0)
                best_rot = max(d.confidence for d in rot_dets)
                if best_rot > best_up + 0.08:
                    return rot_dets + other_objects

        return verified_persons + other_objects
    except Exception as e:
        log.warning("Smart person detection failed on frame: %s", e)
        return detect_frame(frame_bgr, conf=conf, imgsz=imgsz, classes=[0])


def draw_detections(frame_bgr: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """Draw bounding boxes and labels on a copy of the frame."""
    frame = frame_bgr.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det.bbox]
        # Color by confidence
        if det.confidence >= 0.75:
            color = (0, 0, 255)   # red = high confidence
        elif det.confidence >= 0.50:
            color = (0, 165, 255) # orange
        else:
            color = (0, 255, 255) # yellow
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label_text = f"{det.label} {det.confidence:.0%}"
        cv2.putText(
            frame, label_text, (x1, max(y1 - 8, 12)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA
        )
    return frame


def save_evidence_frame(
    frame_bgr: np.ndarray,
    detections: list[Detection],
    output_path: Path,
    quality: int = 90,
) -> None:
    """Save an annotated frame as JPEG evidence."""
    annotated = draw_detections(frame_bgr, detections)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), annotated, [cv2.IMWRITE_JPEG_QUALITY, quality])


def save_thumbnail(frame_bgr: np.ndarray, output_path: Path, max_size: int = 320) -> None:
    """Save a small thumbnail of a frame (no annotations)."""
    h, w = frame_bgr.shape[:2]
    if max(h, w) > max_size:
        scale = max_size / max(h, w)
        frame_bgr = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 75])


def warmup() -> None:
    """Pre-load the YOLO model so the first video doesn't stall."""
    try:
        _load_model()
        log.info("YOLO model warmed up")
    except Exception:
        log.warning("YOLO warmup failed (model will load on first use)")
