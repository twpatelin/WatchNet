"""
WatchNet — Threat & Security Event Detection Engine (v4 — Comprehensive Multi-Model Security Suite).

Integrates:
  1. Base Spatial & Object Intelligence (COCO YOLOv8n):
     - Normal objects & vehicles -> visual non-incident HUD
     - Bladed & impact weapons: knife, baseball bat, scissors
  2. Fire & Smoke Hazard Detection (Fine-tuned YOLOv8n + Chromatic Fallback):
     - Pretrained model: rabahdev/fire-smoke-yolov8n (classes: smoke, fire)
     - Secondary chromatic red-spectrum flame segmentation
  3. Firearm & Weapon Detection (Fine-tuned YOLOv8n):
     - Pretrained model: Subh775/Firearm_Detection_Yolov8n (class: Gun)
  4. Violence & Altercation Detection (Fine-tuned YOLOv8n + Temporal State Machine):
     - Pretrained model: Musawer14/fight_detection_yolov8 (classes: non_violence, violence)
     - Temporal confirmation window (prevents single-frame false positives from dancing/sports)
  5. Spatial & Trajectory Security Analytics:
     - Configurable Polygon Restricted-Zone Intrusion (cv2.pointPolygonTest + outside->inside transition)
     - Prolonged Loitering dwell tracking (>8s in zone)
     - Crowd density gathering (>=3 persons clustered)
  6. Postural & Medical Emergencies (YOLOv8-pose):
     - Skeletal keypoint analysis (torso angle >= 58 deg + aspect ratio >= 1.10)
"""
from __future__ import annotations

import logging
import math
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .detector import Detection
from ..config import get_settings

log = logging.getLogger("watchnet.threat_engine")


@dataclass
class ThreatEvent:
    threat_type: str        # "fire" | "smoke" | "firearm" | "weapon" | "violence" | "zone_intrusion" | "fall_detected" | "loitering" | "crowd_gathering"
    label: str              # User-facing descriptive title
    severity: str           # "low" | "medium" | "high" | "critical"
    confidence: float       # 0.0 - 1.0
    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2)
    details: str = ""
    extra: dict = field(default_factory=dict)


# ─── Thread-Safe Lazy Model Loaders ──────────────────────────────────────────

_models_lock = threading.Lock()
_pose_model = None
_pose_model_failed = False
_fire_smoke_model = None
_fire_smoke_model_failed = False
_firearm_model = None
_firearm_model_failed = False
_knife_model = None
_knife_model_failed = False
_fight_model = None
_fight_model_failed = False


def _load_model_safe(model_attr: str, path_str: str, log_name: str):
    from ultralytics import YOLO
    p = Path(path_str)
    if not p.exists():
        log.warning("%s weights not found on disk at: %s", log_name, p)
        return None
    try:
        m = YOLO(str(p))
        log.info("%s successfully initialized from %s (classes: %s)", log_name, p.name, m.names)
        return m
    except Exception as e:
        log.error("Failed to load %s from %s: %s", log_name, p, e)
        return None


def get_pose_model():
    global _pose_model, _pose_model_failed
    if _pose_model is not None or _pose_model_failed:
        return _pose_model
    with _models_lock:
        if _pose_model is not None or _pose_model_failed:
            return _pose_model
        s = get_settings()
        _pose_model = _load_model_safe("_pose_model", s.pose_model, "YOLOv8-Pose")
        if _pose_model is None:
            _pose_model_failed = True
    return _pose_model


def get_fire_smoke_model():
    global _fire_smoke_model, _fire_smoke_model_failed
    if _fire_smoke_model is not None or _fire_smoke_model_failed:
        return _fire_smoke_model
    with _models_lock:
        if _fire_smoke_model is not None or _fire_smoke_model_failed:
            return _fire_smoke_model
        s = get_settings()
        _fire_smoke_model = _load_model_safe("_fire_smoke_model", s.fire_smoke_model, "Fire/Smoke Model")
        if _fire_smoke_model is None:
            _fire_smoke_model_failed = True
    return _fire_smoke_model


def get_firearm_model():
    global _firearm_model, _firearm_model_failed
    if _firearm_model is not None or _firearm_model_failed:
        return _firearm_model
    with _models_lock:
        if _firearm_model is not None or _firearm_model_failed:
            return _firearm_model
        s = get_settings()
        _firearm_model = _load_model_safe("_firearm_model", s.firearm_model, "Firearm Model")
        if _firearm_model is None:
            _firearm_model_failed = True
    return _firearm_model


def get_knife_model():
    global _knife_model, _knife_model_failed
    if _knife_model is not None or _knife_model_failed:
        return _knife_model
    with _models_lock:
        if _knife_model is not None or _knife_model_failed:
            return _knife_model
        s = get_settings()
        _knife_model = _load_model_safe("_knife_model", s.knife_model, "Knife Model")
        if _knife_model is None:
            _knife_model_failed = True
    return _knife_model


def get_fight_model():
    global _fight_model, _fight_model_failed
    if _fight_model is not None or _fight_model_failed:
        return _fight_model
    with _models_lock:
        if _fight_model is not None or _fight_model_failed:
            return _fight_model
        s = get_settings()
        _fight_model = _load_model_safe("_fight_model", s.fight_model, "Violence/Fight Model")
        if _fight_model is None:
            _fight_model_failed = True
    return _fight_model


# ─── 1. Fire and Smoke Detection (Pretrained Model + Chromatic Fallback) ─────

def detect_fire_and_smoke(
    frame_bgr: np.ndarray,
    ts_sec: float = 0.0,
    tracker_state: Optional[dict] = None,
    source_tag: str = "Live",
    frame_idx: int = 0,
) -> list[ThreatEvent]:
    """
    Detects fire and smoke using fine-tuned YOLOv8n (rabahdev/fire-smoke-yolov8n).
    Classes: 0 -> smoke, 1 -> fire.
    Features:
      - Validates actual class names from model: {0: 'smoke', 1: 'fire'}
      - Suppresses floor pattern / shadow gradient false positives via Laplacian texture analysis
      - Requires temporal confirmation across multiple frames for smoke plumes
      - Chromatic red-spectrum flame segmentation as fallback if model is unavailable
    """
    s = get_settings()
    if not s.fire_detection_enabled:
        return []

    events: list[ThreatEvent] = []
    model = get_fire_smoke_model()
    h_img, w_img = frame_bgr.shape[:2]
    total_pixels = h_img * w_img

    if model is not None:
        try:
            min_c = min(s.fire_conf_min, s.smoke_conf_min)
            results = model.predict(frame_bgr, conf=min_c, verbose=False)
            if results and results[0].boxes is not None:
                r = results[0]
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
                    label_name = r.names.get(cls_id, "").lower()
                    bw = max(x2 - x1, 1.0)
                    bh = max(y2 - y1, 1.0)
                    area_ratio = (bw * bh) / max(total_pixels, 1)

                    if "fire" in label_name:
                        if conf >= s.fire_conf_min:
                            log.info(
                                "[DIAGNOSTIC] [%s #%d] Model: fire_smoke_yolov8n | Class: fire | Conf: %.1f%% | BBox: (%.0f,%.0f,%.0f,%.0f) | Decision: ACCEPTED | DB Candidate: YES",
                                source_tag, frame_idx, conf * 100, x1, y1, x2, y2
                            )
                            events.append(
                                ThreatEvent(
                                    threat_type="fire",
                                    label="Active Fire Hazard Detected",
                                    severity="critical" if conf >= 0.70 else "high",
                                    confidence=round(conf, 3),
                                    bbox=(x1, y1, x2, y2),
                                    details=f"YOLOv8 Fire classifier: {conf:.1%} confidence",
                                    extra={"model": "fire_smoke_yolov8n", "class": "fire"},
                                )
                            )
                        else:
                            log.info(
                                "[DIAGNOSTIC] [%s #%d] Model: fire_smoke_yolov8n | Class: fire | Conf: %.1f%% | BBox: (%.0f,%.0f,%.0f,%.0f) | Decision: REJECTED (Reason: conf below fire_conf_min %.1f%%) | DB Candidate: NO",
                                source_tag, frame_idx, conf * 100, x1, y1, x2, y2, s.fire_conf_min * 100
                            )

                    elif "smoke" in label_name:
                        # Check A: Base confidence threshold
                        if conf < s.smoke_conf_min:
                            log.info(
                                "[DIAGNOSTIC] [%s #%d] Model: fire_smoke_yolov8n | Class: smoke | Conf: %.1f%% | BBox: (%.0f,%.0f,%.0f,%.0f) | Decision: REJECTED (Reason: conf below smoke_conf_min %.1f%%) | DB Candidate: NO",
                                source_tag, frame_idx, conf * 100, x1, y1, x2, y2, s.smoke_conf_min * 100
                            )
                            continue

                        # Check B: Suppress floor patterns / smooth shadow gradients on dark objects
                        # If the candidate smoke box occupies > 18% of the camera FOV, verify texture
                        if area_ratio > 0.18:
                            cx1, cy1 = max(int(x1), 0), max(int(y1), 0)
                            cx2, cy2 = min(int(x2), w_img), min(int(y2), h_img)
                            crop = frame_bgr[cy1:cy2, cx1:cx2]
                            if crop.size > 0:
                                gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                                lap_var = float(cv2.Laplacian(gray_crop, cv2.CV_64F).var())
                                if conf < 0.85 and lap_var < 28.0:
                                    log.info(
                                        "[DIAGNOSTIC] [%s #%d] Model: fire_smoke_yolov8n | Class: smoke | Conf: %.1f%% | BBox: (%.0f,%.0f,%.0f,%.0f) | Decision: REJECTED (Reason: floor/shadow gradient without smoke plume dispersion, Laplacian var=%.1f < 28.0) | DB Candidate: NO",
                                        source_tag, frame_idx, conf * 100, x1, y1, x2, y2, lap_var
                                    )
                                    continue

                        # Check C: Temporal confirmation for smoke
                        if tracker_state is not None:
                            smoke_hist = tracker_state.setdefault("smoke_hits", [])
                            smoke_hist.append((ts_sec, conf, (x1, y1, x2, y2)))
                            window = s.smoke_temporal_window_sec
                            recent_hits = [h for h in smoke_hist if ts_sec - h[0] <= window]
                            tracker_state["smoke_hits"] = recent_hits
                            if len(recent_hits) < s.smoke_min_hits:
                                log.info(
                                    "[DIAGNOSTIC] [%s #%d] Model: fire_smoke_yolov8n | Class: smoke | Conf: %.1f%% | BBox: (%.0f,%.0f,%.0f,%.0f) | Decision: REJECTED (Reason: pending temporal confirmation, %d/%d hits in %.1fs) | DB Candidate: NO",
                                    source_tag, frame_idx, conf * 100, x1, y1, x2, y2, len(recent_hits), s.smoke_min_hits, window
                                )
                                continue

                        log.info(
                            "[DIAGNOSTIC] [%s #%d] Model: fire_smoke_yolov8n | Class: smoke | Conf: %.1f%% | BBox: (%.0f,%.0f,%.0f,%.0f) | Decision: ACCEPTED (Temporal confirmed) | DB Candidate: YES",
                            source_tag, frame_idx, conf * 100, x1, y1, x2, y2
                        )
                        events.append(
                            ThreatEvent(
                                threat_type="smoke",
                                label="Smoke Inhalation Hazard Detected",
                                severity="high" if conf >= 0.82 else "medium",
                                confidence=round(conf, 3),
                                bbox=(x1, y1, x2, y2),
                                details=f"YOLOv8 Smoke plume classifier: {conf:.1%} confidence",
                                extra={"model": "fire_smoke_yolov8n", "class": "smoke"},
                            )
                        )
        except Exception as exc:
            log.warning("Fire/Smoke YOLO model inference error: %s", exc)
    else:
        log.warning("Fire/Smoke YOLO model is NOT loaded (weights missing or failed)")

    # Secondary chromatic flame segmentation ONLY as fallback if neural model is unavailable
    if model is None and not any(e.threat_type == "fire" for e in events):
        chromatic_flames = detect_flame_anomalies(frame_bgr)
        events.extend(chromatic_flames)

    return events


def detect_flame_anomalies(frame_bgr: np.ndarray) -> list[ThreatEvent]:
    """
    Detect active flame/fire regions using chromatic and luminance segmentation.
    Flames exhibit dominant red spectrum (R > 170, R > G > B), high saturation
    in orange/yellow/red hues (HSV H: 0-28, S > 60, V > 175).
    """
    h_img, w_img = frame_bgr.shape[:2]
    total_pixels = h_img * w_img

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    lower_flame = np.array([0, 60, 175], dtype=np.uint8)
    upper_flame = np.array([28, 255, 255], dtype=np.uint8)
    hsv_mask = cv2.inRange(hsv, lower_flame, upper_flame)

    b, g, r = cv2.split(frame_bgr)
    rgb_rule = (r > 170) & (r > g) & (g >= b)
    combined = cv2.bitwise_and(hsv_mask, hsv_mask, mask=rgb_rule.astype(np.uint8) * 255)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    events: list[ThreatEvent] = []

    min_area = total_pixels * 0.003
    max_area = total_pixels * 0.40

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if min_area <= area <= max_area:
            x, y, w, h = cv2.boundingRect(cnt)
            conf = min(0.96, round(0.72 + (area / total_pixels) * 5.0, 2))
            events.append(
                ThreatEvent(
                    threat_type="fire",
                    label="Fire / Flame Anomaly Detected",
                    severity="critical",
                    confidence=conf,
                    bbox=(float(x), float(y), float(x + w), float(y + h)),
                    details=f"Flame chromatic signature: {int(area)} px area",
                    extra={"method": "chromatic_segmentation"},
                )
            )

    return events


# ─── 2. Firearm and Weapon Detection ─────────────────────────────────────────

def detect_firearms_and_weapons(
    frame_bgr: np.ndarray,
    base_detections: list[Detection],
    source_tag: str = "Live",
    frame_idx: int = 0,
) -> list[ThreatEvent]:
    """
    Identifies weapons:
      1. Firearms (Handguns, Rifles) via fine-tuned Subh775/Firearm_Detection_Yolov8n.
      2. Sharp weapons (Knife) via fine-tuned Knife YOLOv8 and base YOLOv8n.
      3. Impact weapons (Baseball bat, Scissors) via base YOLOv8n.
    """
    s = get_settings()
    if not s.weapon_detection_enabled:
        return []

    events: list[ThreatEvent] = []

    # 1. Dedicated Knife Model (fine-tuned on knives, e.g. MehmetAliKOYLU/Knife-Detector)
    knife_m = get_knife_model()
    detected_knife = False
    if knife_m is not None:
        try:
            results = knife_m.predict(frame_bgr, conf=s.knife_conf_min, verbose=False)
            if results and results[0].boxes is not None:
                for box in results[0].boxes:
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
                    detected_knife = True
                    log.info(
                        "[DIAGNOSTIC] [%s #%d] Model: knife_yolov8n | Class: knife | Conf: %.1f%% | BBox: (%.0f,%.0f,%.0f,%.0f) | Decision: ACCEPTED | DB Candidate: YES",
                        source_tag, frame_idx, conf * 100, x1, y1, x2, y2
                    )
                    events.append(
                        ThreatEvent(
                            threat_type="weapon",
                            label="Edged Weapon Detected (Knife)",
                            severity="critical" if conf >= 0.65 else "high",
                            confidence=round(conf, 3),
                            bbox=(x1, y1, x2, y2),
                            details=f"Edged knife weapon detected by fine-tuned YOLOv8 ({conf:.1%} conf)",
                            extra={"weapon_type": "knife", "model": "knife_yolov8n"},
                        )
                    )
        except Exception as exc:
            log.warning("Knife model inference error: %s", exc)

    # 2. Evaluate base detections for bladed / impact weapons
    for det in base_detections:
        lbl = det.label.lower()
        if lbl == "knife" and not detected_knife:
            log.info(
                "[DIAGNOSTIC] [%s #%d] Model: yolov8n_coco | Class: knife | Conf: %.1f%% | BBox: %s | Decision: ACCEPTED | DB Candidate: YES",
                source_tag, frame_idx, det.confidence * 100, det.bbox
            )
            events.append(
                ThreatEvent(
                    threat_type="weapon",
                    label="Edged Weapon Detected (Knife)",
                    severity="critical" if det.confidence >= 0.60 else "high",
                    confidence=round(det.confidence, 3),
                    bbox=det.bbox,
                    details="Bladed knife weapon classified by YOLOv8",
                    extra={"weapon_type": "knife", "model": "yolov8n_coco"},
                )
            )
        elif lbl == "baseball bat":
            log.info(
                "[DIAGNOSTIC] [%s #%d] Model: yolov8n_coco | Class: baseball bat | Conf: %.1f%% | BBox: %s | Decision: ACCEPTED | DB Candidate: YES",
                source_tag, frame_idx, det.confidence * 100, det.bbox
            )
            events.append(
                ThreatEvent(
                    threat_type="weapon",
                    label="Blunt Impact Weapon (Bat)",
                    severity="high" if det.confidence >= 0.55 else "medium",
                    confidence=round(det.confidence, 3),
                    bbox=det.bbox,
                    details="Blunt impact weapon detected in surveillance field",
                    extra={"weapon_type": "bat", "model": "yolov8n_coco"},
                )
            )
        elif lbl == "scissors":
            log.info(
                "[DIAGNOSTIC] [%s #%d] Model: yolov8n_coco | Class: scissors | Conf: %.1f%% | BBox: %s | Decision: ACCEPTED | DB Candidate: YES",
                source_tag, frame_idx, det.confidence * 100, det.bbox
            )
            events.append(
                ThreatEvent(
                    threat_type="weapon",
                    label="Sharp Tool (Scissors)",
                    severity="medium",
                    confidence=round(det.confidence, 3),
                    bbox=det.bbox,
                    details="Sharp pointed tool classified by YOLOv8",
                    extra={"weapon_type": "scissors", "model": "yolov8n_coco"},
                )
            )

    # 3. Dedicated Firearm Model
    firearm_m = get_firearm_model()
    if firearm_m is not None:
        try:
            results = firearm_m.predict(frame_bgr, conf=s.firearm_conf_min, verbose=False)
            if results and results[0].boxes is not None:
                h_img, w_img = frame_bgr.shape[:2]
                for box in results[0].boxes:
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
                    bw = x2 - x1
                    bh = y2 - y1
                    # A firearm box should not be a giant full-body vertical human silhouette (> 60% frame height with narrow aspect)
                    if bh > 0.60 * h_img and (bw / max(1.0, bh)) < 0.50:
                        log.info(
                            "[DIAGNOSTIC] [%s #%d] Model: firearm_yolov8n | Class: firearm | Conf: %.1f%% | BBox: (%.0f,%.0f,%.0f,%.0f) | Decision: REJECTED (Reason: human silhouette dimension check) | DB Candidate: NO",
                            source_tag, frame_idx, conf * 100, x1, y1, x2, y2
                        )
                        continue

                    log.info(
                        "[DIAGNOSTIC] [%s #%d] Model: firearm_yolov8n | Class: firearm | Conf: %.1f%% | BBox: (%.0f,%.0f,%.0f,%.0f) | Decision: ACCEPTED | DB Candidate: YES",
                        source_tag, frame_idx, conf * 100, x1, y1, x2, y2
                    )
                    events.append(
                        ThreatEvent(
                            threat_type="firearm",
                            label="Firearm Detected (Gun)",
                            severity="critical",
                            confidence=round(conf, 3),
                            bbox=(x1, y1, x2, y2),
                            details=f"Firearm classified by fine-tuned YOLOv8 ({conf:.1%} conf)",
                            extra={"weapon_type": "firearm", "model": "firearm_yolov8n"},
                        )
                    )
        except Exception as exc:
            log.warning("Firearm model inference error: %s", exc)

    return events


# ─── 3. Violence & Altercation Detection (With Temporal Window) ─────────────

def detect_violence_and_fighting(
    frame_bgr: np.ndarray,
    ts_sec: float,
    tracker_state: Optional[dict] = None,
    source_tag: str = "Live",
    frame_idx: int = 0,
) -> list[ThreatEvent]:
    """
    Detects physical fights and violence using Musawer14/fight_detection_yolov8.
    Applies a temporal state machine to require confirmation across >= 2 frames
    within violence_temporal_window_sec, eliminating single-frame false alarms
    caused by running, sports, or dancing.
    """
    s = get_settings()
    if not s.violence_detection_enabled:
        return []

    fight_m = get_fight_model()
    if fight_m is None:
        return []

    events: list[ThreatEvent] = []

    try:
        results = fight_m.predict(frame_bgr, conf=s.violence_conf_min, verbose=False)
        if not results or results[0].boxes is None:
            return []

        r = results[0]
        detected_violence_boxes = []

        for box in r.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label_name = r.names.get(cls_id, "").lower()

            # The model predicts classes: {0: 'non_violence', 1: 'violence'}
            if "violence" in label_name and "non" not in label_name and conf >= s.violence_conf_min:
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
                detected_violence_boxes.append((conf, (x1, y1, x2, y2)))

        if detected_violence_boxes:
            best_conf, best_bbox = max(detected_violence_boxes, key=lambda item: item[0])

            # Apply temporal confirmation window
            if tracker_state is not None:
                history = tracker_state.setdefault("violence_hits", [])
                history.append(ts_sec)
                # Keep only hits within window
                window = s.violence_temporal_window_sec
                recent_hits = [t for t in history if ts_sec - t <= window]
                tracker_state["violence_hits"] = recent_hits

                # Verify temporal threshold
                if len(recent_hits) >= s.violence_min_hits:
                    log.info(
                        "[DIAGNOSTIC] [%s #%d] Model: fight_yolov8n | Class: violence | Conf: %.1f%% | BBox: %s | Decision: ACCEPTED (Temporal confirmed %d/%d hits in %.1fs) | DB Candidate: YES",
                        source_tag, frame_idx, best_conf * 100, best_bbox, len(recent_hits), s.violence_min_hits, window
                    )
                    events.append(
                        ThreatEvent(
                            threat_type="violence",
                            label="Physical Altercation / Violence Detected",
                            severity="critical" if best_conf >= 0.70 else "high",
                            confidence=round(best_conf, 3),
                            bbox=best_bbox,
                            details=f"Violence classifier verified ({len(recent_hits)} frame hits in {window:.1f}s)",
                            extra={"hits": len(recent_hits), "model": "fight_yolov8n"},
                        )
                    )
                else:
                    log.info(
                        "[DIAGNOSTIC] [%s #%d] Model: fight_yolov8n | Class: violence | Conf: %.1f%% | BBox: %s | Decision: REJECTED (Reason: pending temporal confirmation, %d/%d hits in %.1fs) | DB Candidate: NO",
                        source_tag, frame_idx, best_conf * 100, best_bbox, len(recent_hits), s.violence_min_hits, window
                    )
            else:
                events.append(
                    ThreatEvent(
                        threat_type="violence",
                        label="Physical Altercation / Violence Detected",
                        severity="high",
                        confidence=round(best_conf, 3),
                        bbox=best_bbox,
                        details=f"Violence classifier: {best_conf:.1%} confidence",
                        extra={"model": "fight_yolov8n"},
                    )
                )

    except Exception as exc:
        log.warning("Violence model inference error: %s", exc)

    return events


# ─── 4. Pose-Based Fall Detection ────────────────────────────────────────────

def detect_falls_with_pose(
    frame_bgr: np.ndarray,
    ts_sec: float,
    tracker_state: Optional[dict] = None,
    source_tag: str = "Live",
    frame_idx: int = 0,
) -> tuple[list[ThreatEvent], list[dict]]:
    """
    Detects person collapse / falls using YOLOv8-pose skeleton analysis.
    Criteria:
      1. Rejects bottom-truncated close-up crops where hips are out of frame (prevents webcam sitting false alarms).
      2. Rejects upright/seated postures where head is clearly above shoulders and torso angle is vertical.
      3. Requires torso inclination angle >= fall_torso_angle_min_deg (>= 58 deg from vertical)
         OR verified horizontal prone aspect ratio >= 1.40.
      4. Requires temporal confirmation across >= fall_min_hits frames within fall_temporal_window_sec.
    """
    s = get_settings()
    if not s.fall_detection_enabled:
        return [], []

    pose_model = get_pose_model()
    if pose_model is None:
        return [], []

    events: list[ThreatEvent] = []
    skeletons: list[dict] = []
    h_img, w_img = frame_bgr.shape[:2]

    try:
        results = pose_model.predict(frame_bgr, conf=s.fall_min_conf, verbose=False)
        if not results or results[0].keypoints is None:
            return [], []

        r = results[0]
        boxes = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else []
        confs = r.boxes.conf.cpu().numpy() if r.boxes is not None else []
        kpts_xy = r.keypoints.xy.cpu().numpy()
        kpts_conf = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else None

        for idx, box in enumerate(boxes):
            x1, y1, x2, y2 = [float(v) for v in box]
            conf = float(confs[idx]) if idx < len(confs) else 0.5
            bw = max(x2 - x1, 1.0)
            bh = max(y2 - y1, 1.0)
            aspect_ratio = bw / bh

            kp = kpts_xy[idx]
            kp_c = kpts_conf[idx] if kpts_conf is not None else np.ones(17)

            skeletons.append({"bbox": (x1, y1, x2, y2), "kpts": kp, "conf": conf, "is_fall": False})

            ls, rs = kp[5], kp[6]
            lh, rh = kp[11], kp[12]

            ls_c, rs_c = float(kp_c[5]), float(kp_c[6])
            lh_c, rh_c = float(kp_c[11]), float(kp_c[12])

            has_shoulders = (ls_c > 0.25 or rs_c > 0.25)
            has_hips = (lh_c > 0.20 or rh_c > 0.20)

            # Check 1: Bottom truncation (close-up webcam / seated at desk)
            is_bottom_truncated = (y2 >= 0.93 * h_img)
            if is_bottom_truncated and not has_hips:
                log.info(
                    "[DIAGNOSTIC] [%s #%d] Model: YOLOv8-Pose | Class: person_fall_candidate | Conf: %.1f%% | BBox: (%.0f,%.0f,%.0f,%.0f) | Decision: REJECTED (Reason: bottom-truncated close-up crop y2=%.0f, hips unobserved; insufficient evidence) | DB Candidate: NO",
                    source_tag, frame_idx, conf * 100, x1, y1, x2, y2, y2
                )
                continue

            # Check 2: Head vertical position relative to shoulders
            head_pts_y = [float(kp[i][1]) for i in range(5) if float(kp_c[i]) > 0.20]
            shoulder_pts_y = [float(kp[i][1]) for i in (5, 6) if float(kp_c[i]) > 0.20]
            head_y = min(head_pts_y) if head_pts_y else y1
            shoulder_y = min(shoulder_pts_y) if shoulder_pts_y else y1
            is_head_above_shoulders = (shoulder_y - head_y > 0.10 * bh)

            torso_angle = 0.0
            if has_shoulders and has_hips:
                if ls_c > 0.25 and rs_c > 0.25:
                    sx, sy = (ls[0] + rs[0]) / 2.0, (ls[1] + rs[1]) / 2.0
                elif ls_c > 0.25:
                    sx, sy = ls[0], ls[1]
                else:
                    sx, sy = rs[0], rs[1]

                if lh_c > 0.20 and rh_c > 0.20:
                    hx, hy = (lh[0] + rh[0]) / 2.0, (lh[1] + rh[1]) / 2.0
                elif lh_c > 0.20:
                    hx, hy = lh[0], lh[1]
                else:
                    hx, hy = rh[0], rh[1]

                dx = abs(sx - hx)
                dy = abs(sy - hy)
                torso_angle = math.degrees(math.atan2(dx, max(dy, 1e-4)))

            # Check 3: Upright / seated posture rejection
            if has_shoulders and has_hips:
                if torso_angle < 48.0 or (is_head_above_shoulders and torso_angle < 55.0 and aspect_ratio < 1.35):
                    log.info(
                        "[DIAGNOSTIC] [%s #%d] Model: YOLOv8-Pose | Class: person_fall_candidate | Conf: %.1f%% | BBox: (%.0f,%.0f,%.0f,%.0f) | Decision: REJECTED (Reason: upright/seated posture, torso_angle=%.1f deg, head above shoulders) | DB Candidate: NO",
                        source_tag, frame_idx, conf * 100, x1, y1, x2, y2, torso_angle
                    )
                    continue

            # Check 4: Missing hips without verified horizontal posture
            if not has_hips:
                shoulders_horizontal = (has_shoulders and abs(ls[0] - rs[0]) > 1.6 * abs(ls[1] - rs[1]))
                if not (aspect_ratio >= 1.40 and not is_bottom_truncated and shoulders_horizontal):
                    log.info(
                        "[DIAGNOSTIC] [%s #%d] Model: YOLOv8-Pose | Class: person_fall_candidate | Conf: %.1f%% | BBox: (%.0f,%.0f,%.0f,%.0f) | Decision: REJECTED (Reason: missing hips and posture not verified horizontal) | DB Candidate: NO",
                        source_tag, frame_idx, conf * 100, x1, y1, x2, y2
                    )
                    continue

            # Candidate fall evaluation
            is_candidate = False
            if has_shoulders and has_hips and torso_angle >= s.fall_torso_angle_min_deg:
                is_candidate = True
            elif aspect_ratio >= 1.40 and not is_bottom_truncated:
                is_candidate = True

            if is_candidate:
                # Check 5: Temporal confirmation
                if tracker_state is not None:
                    fall_hist = tracker_state.setdefault("fall_hits", [])
                    fall_hist.append((ts_sec, conf, torso_angle, (x1, y1, x2, y2)))
                    window = s.fall_temporal_window_sec
                    recent_hits = [h for h in fall_hist if ts_sec - h[0] <= window]
                    tracker_state["fall_hits"] = recent_hits
                    if len(recent_hits) < s.fall_min_hits:
                        log.info(
                            "[DIAGNOSTIC] [%s #%d] Model: YOLOv8-Pose | Class: fall_detected | Conf: %.1f%% | BBox: (%.0f,%.0f,%.0f,%.0f) | Decision: REJECTED (Reason: pending temporal confirmation, %d/%d hits in %.1fs) | DB Candidate: NO",
                            source_tag, frame_idx, conf * 100, x1, y1, x2, y2, len(recent_hits), s.fall_min_hits, window
                        )
                        continue

                fall_confidence = min(0.98, max(conf, 0.65) * (1.0 + min(aspect_ratio - 1.0, 0.5) * 0.3))
                skeletons[-1]["is_fall"] = True

                log.info(
                    "[DIAGNOSTIC] [%s #%d] Model: YOLOv8-Pose | Class: fall_detected | Conf: %.1f%% | BBox: (%.0f,%.0f,%.0f,%.0f) | Decision: ACCEPTED (Torso angle=%.1f deg, aspect=%.2f) | DB Candidate: YES",
                    source_tag, frame_idx, conf * 100, x1, y1, x2, y2, torso_angle, aspect_ratio
                )

                events.append(
                    ThreatEvent(
                        threat_type="fall_detected",
                        label="Medical Emergency: Person Fall Detected",
                        severity="critical",
                        confidence=round(float(fall_confidence), 3),
                        bbox=(x1, y1, x2, y2),
                        details=f"Pose analysis: torso angle={torso_angle:.1f}deg, aspect_ratio={aspect_ratio:.2f}",
                        extra={"torso_angle": torso_angle, "aspect_ratio": aspect_ratio, "model": "yolov8n_pose"},
                    )
                )

    except Exception as exc:
        log.warning("Pose fall detection error: %s", exc)

    return events, skeletons


# ─── 5. Trajectory Tracking & Polygon Zone Intrusion ─────────────────────────

def get_polygon_pixel_points(polygon_norm: list[tuple[float, float]], w_img: int, h_img: int) -> np.ndarray:
    pts = [[int(x * w_img), int(y * h_img)] for x, y in polygon_norm]
    return np.array(pts, dtype=np.int32)


def is_point_inside_polygon(pt: tuple[float, float], poly_pts: np.ndarray) -> bool:
    dist = cv2.pointPolygonTest(poly_pts, (float(pt[0]), float(pt[1])), False)
    return dist >= 0


def update_person_trajectories_and_zones(
    persons: list[Detection],
    ts_sec: float,
    tracker_state: dict,
    w_img: int,
    h_img: int,
    max_match_dist_px: float = 85.0,
) -> tuple[list[ThreatEvent], list[ThreatEvent]]:
    """
    Tracks persons across frames:
      1. Restricted Zone Intrusion: Triggered ONLY when a person transitions from outside -> inside.
      2. Prolonged Loitering: Triggered when stationary in zone > loitering_threshold_sec.
    """
    s = get_settings()
    zone_events: list[ThreatEvent] = []
    loiter_events: list[ThreatEvent] = []

    poly_pts = get_polygon_pixel_points(s.restricted_polygon, w_img, h_img)
    tracks = tracker_state.setdefault("tracks", [])
    next_track_id = tracker_state.setdefault("next_track_id", 1)

    current_items = []
    for p in persons:
        x1, y1, x2, y2 = p.bbox
        cx = (x1 + x2) / 2.0
        cy = y2
        in_zone = is_point_inside_polygon((cx, cy), poly_pts)
        current_items.append({"cx": cx, "cy": cy, "det": p, "in_zone": in_zone})

    updated_tracks = []
    used_indices = set()

    for track in tracks:
        best_dist = float("inf")
        best_idx = None
        for i, item in enumerate(current_items):
            if i in used_indices:
                continue
            dist = math.hypot(item["cx"] - track["cx"], item["cy"] - track["cy"])
            if dist < best_dist and dist < max_match_dist_px:
                best_dist = dist
                best_idx = i

        if best_idx is not None:
            item = current_items[best_idx]
            used_indices.add(best_idx)

            prev_in_zone = track.get("in_zone", False)
            curr_in_zone = item["in_zone"]

            track["last_seen"] = ts_sec
            track["cx"] = (track["cx"] * 0.6) + (item["cx"] * 0.4)
            track["cy"] = (track["cy"] * 0.6) + (item["cy"] * 0.4)
            track["bbox"] = item["det"].bbox
            track["confidence"] = item["det"].confidence
            track["positions"].append((item["cx"], item["cy"], ts_sec))
            if len(track["positions"]) > 30:
                track["positions"] = track["positions"][-30:]

            # Zone intrusion occurs when crossing into zone
            if s.restricted_zone_enabled:
                if curr_in_zone and not track.get("alerted_zone", False):
                    track["alerted_zone"] = True
                    zone_events.append(
                        ThreatEvent(
                            threat_type="zone_intrusion",
                            label=f"Restricted Zone Intrusion (Track #{track['id']})",
                            severity="high",
                            confidence=round(item["det"].confidence, 3),
                            bbox=item["det"].bbox,
                            details=f"Track #{track['id']} crossed security boundary at ({int(item['cx'])}, {int(item['cy'])})",
                            extra={"track_id": track["id"]},
                        )
                    )
                elif not curr_in_zone and track.get("alerted_zone", False):
                    track["alerted_zone"] = False

            track["in_zone"] = curr_in_zone

            # Loitering check (only inside monitored perimeter)
            duration = ts_sec - track["first_seen"]
            if curr_in_zone and duration >= s.loitering_threshold_sec and not track.get("alerted_loiter", False):
                first_cx, first_cy, _ = track["positions"][0]
                total_disp = math.hypot(track["cx"] - first_cx, track["cy"] - first_cy)
                if total_disp < 90.0:
                    track["alerted_loiter"] = True
                    loiter_events.append(
                        ThreatEvent(
                            threat_type="loitering",
                            label=f"Prolonged Loitering (Track #{track['id']}, {int(duration)}s)",
                            severity="medium",
                            confidence=round(item["det"].confidence, 3),
                            bbox=item["det"].bbox,
                            details=f"Track #{track['id']} stationary for {duration:.1f}s (disp: {int(total_disp)}px)",
                            extra={"track_id": track["id"]},
                        )
                    )

            updated_tracks.append(track)
        else:
            if ts_sec - track["last_seen"] < 4.0:
                updated_tracks.append(track)

    for i, item in enumerate(current_items):
        if i not in used_indices:
            tid = next_track_id
            next_track_id += 1
            curr_in_zone = item["in_zone"]
            alerted_zone = False

            if s.restricted_zone_enabled and curr_in_zone:
                alerted_zone = True
                zone_events.append(
                    ThreatEvent(
                        threat_type="zone_intrusion",
                        label=f"Restricted Zone Intrusion (Track #{tid})",
                        severity="high",
                        confidence=round(item["det"].confidence, 3),
                        bbox=item["det"].bbox,
                        details=f"Track #{tid} detected inside perimeter at ({int(item['cx'])}, {int(item['cy'])})",
                        extra={"track_id": tid},
                    )
                )

            updated_tracks.append({
                "id": tid,
                "first_seen": ts_sec,
                "last_seen": ts_sec,
                "cx": item["cx"],
                "cy": item["cy"],
                "bbox": item["det"].bbox,
                "confidence": item["det"].confidence,
                "positions": [(item["cx"], item["cy"], ts_sec)],
                "in_zone": curr_in_zone,
                "alerted_zone": alerted_zone,
                "alerted_loiter": False,
            })

    tracker_state["tracks"] = updated_tracks
    tracker_state["next_track_id"] = next_track_id

    return zone_events, loiter_events


# ─── Master Threat Analysis Pipeline ────────────────────────────────────────

def analyze_frame_threats(
    frame_bgr: np.ndarray,
    detections: list[Detection],
    ts_sec: float,
    tracker_state: Optional[dict] = None,
    source_tag: str = "Live",
    frame_idx: int = 0,
) -> tuple[list[ThreatEvent], list[Detection]]:
    """
    Unified multi-model threat analysis entrypoint.
    Executes:
      1. Fire & Smoke Hazard Detection (Model + Chromatic)
      2. Weapon & Firearm Detection (Dedicated Firearm Model + Base COCO)
      3. Violence & Physical Fight Detection (Model + Temporal confirmation)
      4. Posture & Fall Detection (YOLOv8-pose)
      5. Spatial Polygon Restricted-Zone Intrusion & Loitering
      6. Crowd Density Clustering
    Returns:
      (threat_events, normal_detections)
    """
    s = get_settings()
    h_img, w_img = frame_bgr.shape[:2]

    threat_events: list[ThreatEvent] = []
    normal_objects: list[Detection] = []

    persons: list[Detection] = []
    vehicles: list[Detection] = []

    # 1. Parse base YOLO object detections
    for det in detections:
        lbl = det.label.lower()
        if lbl == "person":
            persons.append(det)
        elif lbl in ("car", "truck", "bus", "motorcycle"):
            vehicles.append(det)
        elif lbl in ("knife", "baseball bat", "scissors"):
            pass  # handled in weapon detector
        else:
            normal_objects.append(det)

    if tracker_state is None:
        tracker_state = {}

    # 2. Fire and Smoke Detection
    fire_smoke_events = detect_fire_and_smoke(
        frame_bgr, ts_sec=ts_sec, tracker_state=tracker_state, source_tag=source_tag, frame_idx=frame_idx
    )
    threat_events.extend(fire_smoke_events)

    # 3. Weapons and Firearms Detection
    weapon_events = detect_firearms_and_weapons(
        frame_bgr, detections, source_tag=source_tag, frame_idx=frame_idx
    )
    threat_events.extend(weapon_events)

    # 4. Violence & Fighting Detection
    violence_events = detect_violence_and_fighting(
        frame_bgr, ts_sec, tracker_state, source_tag=source_tag, frame_idx=frame_idx
    )
    threat_events.extend(violence_events)

    # 5. Fall Detection via YOLOv8-pose
    fall_events, skeletons = detect_falls_with_pose(
        frame_bgr, ts_sec, tracker_state, source_tag=source_tag, frame_idx=frame_idx
    )
    threat_events.extend(fall_events)
    tracker_state["latest_skeletons"] = skeletons

    # 6. Polygon Zone Intrusion & Loitering
    zone_events, loiter_events = update_person_trajectories_and_zones(
        persons, ts_sec, tracker_state, w_img, h_img
    )
    threat_events.extend(zone_events)
    threat_events.extend(loiter_events)

    # Separate intruding/fallen persons from normal pedestrians
    intruded_bboxes = {ev.bbox for ev in zone_events + fall_events}
    for p in persons:
        if p.bbox not in intruded_bboxes:
            normal_objects.append(p)

    # 7. Crowd Gathering Detection
    if len(persons) >= s.crowd_threshold_count:
        all_x1 = min(p.bbox[0] for p in persons)
        all_y1 = min(p.bbox[1] for p in persons)
        all_x2 = max(p.bbox[2] for p in persons)
        all_y2 = max(p.bbox[3] for p in persons)
        avg_conf = sum(p.confidence for p in persons) / len(persons)
        threat_events.append(
            ThreatEvent(
                threat_type="crowd_gathering",
                label=f"Crowd Gathering Alert ({len(persons)} persons)",
                severity="medium",
                confidence=round(avg_conf, 3),
                bbox=(all_x1, all_y1, all_x2, all_y2),
                details=f"{len(persons)} persons clustered in camera FOV",
            )
        )

    # 8. Vehicles in restricted zone
    poly_pts = get_polygon_pixel_points(s.restricted_polygon, w_img, h_img)
    for v in vehicles:
        vx1, vy1, vx2, vy2 = v.bbox
        vcx = (vx1 + vx2) / 2.0
        vcy = (vy1 + vy2) / 2.0
        if s.restricted_zone_enabled and is_point_inside_polygon((vcx, vcy), poly_pts):
            threat_events.append(
                ThreatEvent(
                    threat_type="vehicle_intrusion",
                    label=f"Vehicle in Restricted Zone ({v.label})",
                    severity="medium",
                    confidence=v.confidence,
                    bbox=v.bbox,
                    details=f"{v.label} inside designated secured polygon",
                )
            )
        else:
            normal_objects.append(v)

    return threat_events, normal_objects


# ─── Frame Annotation HUD ───────────────────────────────────────────────────

def draw_security_hud(
    frame_bgr: np.ndarray,
    detections: list[Detection],
    threat_events: list[ThreatEvent],
    draw_zone: bool = True,
    tracker_state: Optional[dict] = None,
) -> np.ndarray:
    """
    Renders professional CCTV surveillance HUD with distinct threat badges.
    """
    canvas = frame_bgr.copy()
    h_img, w_img = canvas.shape[:2]
    s = get_settings()

    # 1. Draw Configurable Restricted Security Polygon Zone
    if draw_zone and s.restricted_zone_enabled:
        poly_pts = get_polygon_pixel_points(s.restricted_polygon, w_img, h_img)

        overlay = canvas.copy()
        cv2.fillPoly(overlay, [poly_pts], (0, 0, 160))
        cv2.addWeighted(overlay, 0.12, canvas, 0.88, 0, canvas)
        cv2.polylines(canvas, [poly_pts], isClosed=True, color=(0, 180, 255), thickness=2, lineType=cv2.LINE_AA)

        for pt in poly_pts:
            cv2.circle(canvas, (int(pt[0]), int(pt[1])), 4, (0, 220, 255), -1, cv2.LINE_AA)

        min_x = int(np.min(poly_pts[:, 0]))
        min_y = int(np.min(poly_pts[:, 1]))
        tag_text = "RESTRICTED SECURITY ZONE (POLYGON)"
        (tw, th), _ = cv2.getTextSize(tag_text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        cv2.rectangle(canvas, (min_x, max(min_y - th - 8, 0)), (min_x + tw + 10, max(min_y, th + 8)), (0, 160, 255), -1)
        cv2.putText(
            canvas, tag_text,
            (min_x + 5, max(min_y - 4, th + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
            (0, 0, 0), 1, cv2.LINE_AA
        )

    # 2. Draw Trajectory Lines for Active Tracks
    if tracker_state and "tracks" in tracker_state:
        for tr in tracker_state["tracks"]:
            positions = tr.get("positions", [])
            if len(positions) >= 2:
                for i in range(1, len(positions)):
                    pt1 = (int(positions[i - 1][0]), int(positions[i - 1][1]))
                    pt2 = (int(positions[i][0]), int(positions[i][1]))
                    cv2.line(canvas, pt1, pt2, (0, 255, 200), 1, cv2.LINE_AA)

    # 3. Draw Normal Objects (Green / Cyan - Non Threatening)
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det.bbox]
        color = (255, 180, 0) if det.label == "person" else (220, 220, 0)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
        lbl = f"{det.label} {det.confidence:.0%}"
        cv2.putText(
            canvas, lbl, (x1, max(y1 - 6, 12)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA
        )

    # 4. Draw Active Threat Events (Distinct Colors per Threat Category)
    threat_colors = {
        "fire":              (0, 0, 255),     # Flame Red
        "smoke":             (60, 100, 200),  # Grey-Orange Plume
        "firearm":           (0, 0, 255),     # Crimson Red
        "weapon":            (0, 50, 220),    # Dark Red
        "violence":          (180, 0, 220),   # Magenta / Violent Alert
        "zone_intrusion":    (0, 140, 255),   # Deep Orange
        "fall_detected":     (0, 180, 255),   # Amber Yellow
        "loitering":         (0, 220, 255),   # Yellow
        "crowd_gathering":   (200, 100, 255), # Purple
        "vehicle_intrusion": (255, 180, 0),   # Cyan
    }

    for ev in threat_events:
        x1, y1, x2, y2 = [int(v) for v in ev.bbox]
        color = threat_colors.get(ev.threat_type, (0, 0, 255))

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

        title = f"! {ev.label.upper()} ({ev.confidence:.0%})"
        (tw, th), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
        tag_y1 = max(y1 - th - 10, 0)
        cv2.rectangle(canvas, (x1, tag_y1), (x1 + tw + 10, tag_y1 + th + 8), color, -1)
        cv2.putText(
            canvas, title, (x1 + 5, tag_y1 + th + 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA
        )

    return canvas
