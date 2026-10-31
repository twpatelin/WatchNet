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


@dataclass
class Detection:
    label: str
    confidence: float
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 pixel coords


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
    Supports resolution scaling (imgsz) and class filtering (classes) for CPU optimization.
    Returns a list of Detection objects.
    """
    try:
        model = _load_model()
        predict_kwargs = {"conf": conf, "imgsz": imgsz, "verbose": False}
        if classes is not None:
            predict_kwargs["classes"] = classes
        results = model.predict(frame_bgr, **predict_kwargs)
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
