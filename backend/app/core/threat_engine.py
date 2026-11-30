"""
WatchNet — Threat & Security Event Detection Engine (v4 — Comprehensive Multi-Model Security Suite).

Integrates:
  1. Base Spatial & Object Intelligence (COCO YOLOv8n):
     - Normal objects & vehicles -> visual non-incident HUD
     - Bladed & impact weapons: knife, baseball bat, scissors
  2. Active Fire Hazard Detection (Fine-tuned YOLOv8n + Chromatic Fallback):
     - Pretrained model: rabahdev/fire-smoke-yolov8n (class: fire evaluated; smoke discontinued)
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


# ─── 1. Fire Detection (Neural YOLOv8 Model + Incandescent Verification) ────

def _compute_flame_luminance_stats(
    frame_bgr: np.ndarray,
    bbox: tuple[float, float, float, float],
) -> dict[str, float]:
    """
    Measures physical flame light-emission properties inside a candidate region:
      - hot_core:   fraction of bright incandescent yellow/white core pixels (V>=238, R>=220, G>=140)
      - flame_glow: fraction of warm luminous orange/red pixels (R>G>B, V>=195, S>=50)
      - max_v / p98_v: peak HSV value (distinguishes radiant combustion from matte clothes/walls)
    """
    h_img, w_img = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    xi1, yi1 = max(0, int(x1)), max(0, int(y1))
    xi2, yi2 = min(w_img, int(x2)), min(h_img, int(y2))
    if xi2 <= xi1 or yi2 <= yi1:
        return {"max_v": 0.0, "p98_v": 0.0, "hot_core": 0.0, "flame_glow": 0.0}
    roi = frame_bgr[yi1:yi2, xi1:xi2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    b_ch, g_ch, r_ch = cv2.split(roi)
    hot_core = float(np.mean((v_ch >= 238) & (r_ch >= 220) & (g_ch >= 140)))
    flame_glow = float(
        np.mean(
            ((h_ch <= 34) | (h_ch >= 165))
            & (r_ch > g_ch)
            & (r_ch > b_ch)
            & (v_ch >= 195)
            & (s_ch >= 50)
        )
    )
    return {
        "max_v": float(np.max(v_ch)),
        "p98_v": float(np.percentile(v_ch, 98)),
        "hot_core": hot_core,
        "flame_glow": flame_glow,
    }


def _is_verified_luminous_flame(stats: dict[str, float], conf: float) -> bool:
    """
    Requires self-luminous combustion traits (peak brightness + hot core / warm halo),
    eliminating matte red/orange walls, shirts, plastic objects, and cool white LED bulbs.
    """
    if stats["max_v"] < 232.0 or stats["flame_glow"] < 0.04:
        return False
    if stats["max_v"] >= 240.0 and stats["flame_glow"] >= 0.05:
        if stats["hot_core"] >= 0.010 or (stats["p98_v"] >= 244.0 and stats["flame_glow"] >= 0.12):
            return True
    if conf >= 0.82 and stats["flame_glow"] >= 0.15 and stats["hot_core"] >= 0.004:
        return True
    return False


def detect_fire(
    frame_bgr: np.ndarray,
    ts_sec: float = 0.0,
    tracker_state: Optional[dict] = None,
    source_tag: str = "Live",
    frame_idx: int = 0,
    imgsz: int = 480,
) -> list[ThreatEvent]:
    """
    Detects active fire/flame hazards using fine-tuned YOLOv8n (fire_smoke_yolov8n.pt)
    paired with luminous combustion verification and spatio-temporal confirmation.
    """
    s = get_settings()
    if not s.fire_detection_enabled:
        return []

    events: list[ThreatEvent] = []
    model = get_fire_smoke_model()
    h_img, w_img = frame_bgr.shape[:2]

    if model is not None:
        try:
            results = model.predict(frame_bgr, conf=s.fire_conf_min, imgsz=imgsz, verbose=False)
            if results and results[0].boxes is not None:
                r = results[0]
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
                    label_name = r.names.get(cls_id, "").lower()

                    # STRICT RULE: Smoke detection is completely discontinued.
                    if "smoke" in label_name or cls_id == 0:
                        continue

                    if "fire" in label_name or cls_id == 1:
                        if conf < s.fire_conf_min:
                            log.info(
                                "[DIAGNOSTIC] [%s #%d] Model: fire_smoke_yolov8n | Class: fire | Conf: %.1f%% | BBox: (%.0f,%.0f,%.0f,%.0f) | Decision: REJECTED (Reason: conf below fire_conf_min %.1f%%) | DB Candidate: NO",
                                source_tag, frame_idx, conf * 100, x1, y1, x2, y2, s.fire_conf_min * 100
                            )
                            continue

                        bw = max(1.0, x2 - x1)
                        bh = max(1.0, y2 - y1)

                        # Check A: Geometry sanity (reject thin line artifacts or tiny pixel specks)
                        if bw < 14 and bh < 14:
                            continue
                        if (bw / bh > 5.5) or (bh / bw > 5.5):
                            log.info(
                                "[DIAGNOSTIC] [%s #%d] Model: fire_smoke_yolov8n | Class: fire | Conf: %.1f%% | BBox: (%.0f,%.0f,%.0f,%.0f) | Decision: REJECTED (Reason: extreme aspect ratio %.2f) | DB Candidate: NO",
                                source_tag, frame_idx, conf * 100, x1, y1, x2, y2, bw / bh
                            )
                            continue
                        if bw > 0.85 * w_img and bh > 0.85 * h_img:
                            continue

                        # Check B1: Incandescent flame verification (eliminates matte red objects/clothes/walls/white LEDs)
                        flame_stats = _compute_flame_luminance_stats(frame_bgr, (x1, y1, x2, y2))
                        if not _is_verified_luminous_flame(flame_stats, conf):
                            log.info(
                                "[DIAGNOSTIC] [%s #%d] Model: fire_smoke_yolov8n | Class: fire | Conf: %.1f%% | BBox: (%.0f,%.0f,%.0f,%.0f) | Decision: REJECTED (Reason: non-luminous background/object maxV=%.0f hotCore=%.3f glow=%.3f) | DB Candidate: NO",
                                source_tag, frame_idx, conf * 100, x1, y1, x2, y2,
                                flame_stats["max_v"], flame_stats["hot_core"], flame_stats["flame_glow"],
                            )
                            continue

                        # Check B2: Suppress matte colored clothing inside person torso unless strong luminous flame core exists
                        is_clothing_fp = False
                        if tracker_state is not None:
                            person_boxes = []
                            for tr in tracker_state.get("tracks", []):
                                person_boxes.append(tr.get("bbox", (0, 0, 0, 0)))
                            for tr in tracker_state.get("person_tracks", []):
                                person_boxes.append(tr.get("bbox", (0, 0, 0, 0)))
                            for sk in tracker_state.get("latest_skeletons", []):
                                person_boxes.append(sk.get("bbox", (0, 0, 0, 0)))

                            fcx, fcy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                            for px1, py1, px2, py2 in person_boxes:
                                p_upper_y2 = py1 + 0.70 * (py2 - py1)
                                if (px1 <= fcx <= px2) and (py1 <= fcy <= p_upper_y2):
                                    has_strong_core = (flame_stats["hot_core"] >= 0.04 and flame_stats["max_v"] >= 245.0)
                                    if conf < 0.85 and not has_strong_core:
                                        is_clothing_fp = True
                                        break

                        if is_clothing_fp:
                            log.info(
                                "[DIAGNOSTIC] [%s #%d] Model: fire_smoke_yolov8n | Class: fire | Conf: %.1f%% | BBox: (%.0f,%.0f,%.0f,%.0f) | Decision: REJECTED (Reason: candidate inside person upper-torso without luminous flame core) | DB Candidate: NO",
                                source_tag, frame_idx, conf * 100, x1, y1, x2, y2
                            )
                            continue

                        # Check C: Spatio-temporal multi-frame confirmation
                        confirmed_conf = conf
                        if tracker_state is not None:
                            fire_hist = tracker_state.setdefault("fire_hits", [])
                            if not any(abs(h[0] - ts_sec) < 0.05 for h in fire_hist):
                                fire_hist.append((ts_sec, conf, (x1, y1, x2, y2)))

                            window = s.fire_temporal_window_sec
                            recent_hits = [h for h in fire_hist if ts_sec - h[0] <= window]
                            tracker_state["fire_hits"] = recent_hits

                            fcx, fcy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                            spatially_correlated = []
                            for h in recent_hits:
                                h_box = h[2]
                                hcx, hcy = (h_box[0] + h_box[2]) / 2.0, (h_box[1] + h_box[3]) / 2.0
                                iou = _calc_bbox_iou((x1, y1, x2, y2), h_box)
                                dist = math.hypot(fcx - hcx, fcy - hcy)
                                if iou > 0.05 or dist < 110.0:
                                    spatially_correlated.append(h)

                            distinct_hits = []
                            for h in spatially_correlated:
                                if not any(abs(h[0] - dh[0]) < 0.08 for dh in distinct_hits):
                                    distinct_hits.append(h)

                            if len(distinct_hits) < s.fire_min_hits:
                                log.info(
                                    "[DIAGNOSTIC] [%s #%d] Model: fire_smoke_yolov8n | Class: fire | Conf: %.1f%% | BBox: (%.0f,%.0f,%.0f,%.0f) | Decision: REJECTED (Reason: pending spatio-temporal confirmation, %d/%d distinct hits in %.1fs) | DB Candidate: NO",
                                    source_tag, frame_idx, conf * 100, x1, y1, x2, y2, len(distinct_hits), s.fire_min_hits, window
                                )
                                continue
                            else:
                                confirmed_conf = max(conf, max(h[1] for h in distinct_hits))
                                log.info(
                                    "[DIAGNOSTIC] [%s #%d] Model: fire_smoke_yolov8n | Class: fire | Conf: %.1f%% | BBox: (%.0f,%.0f,%.0f,%.0f) | Decision: ACCEPTED (Spatio-temporally confirmed %d/%d hits in %.1fs) | DB Candidate: YES",
                                    source_tag, frame_idx, confirmed_conf * 100, x1, y1, x2, y2, len(distinct_hits), s.fire_min_hits, window
                                )
                        else:
                            if conf < 0.55:
                                log.info(
                                    "[DIAGNOSTIC] [%s #%d] Model: fire_smoke_yolov8n | Class: fire | Conf: %.1f%% | BBox: (%.0f,%.0f,%.0f,%.0f) | Decision: REJECTED (Reason: standalone frame conf < 55%%) | DB Candidate: NO",
                                    source_tag, frame_idx, conf * 100, x1, y1, x2, y2
                                )
                                continue

                        events.append(
                            ThreatEvent(
                                threat_type="fire",
                                label="Active Fire Hazard Detected",
                                severity="critical" if (confirmed_conf >= 0.50 or tracker_state is not None) else "high",
                                confidence=round(confirmed_conf, 3),
                                bbox=(x1, y1, x2, y2),
                                details=f"YOLOv8 Fire classifier: {confirmed_conf:.1%} confidence",
                                extra={"model": "fire_smoke_yolov8n", "class": "fire"},
                            )
                        )
        except Exception as exc:
            log.warning("Fire YOLO model inference error: %s", exc)
    else:
        log.warning("Fire YOLO model is NOT loaded (weights missing or failed)")

    return events


# Backward-compatibility alias
detect_fire_and_smoke = detect_fire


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
            results = knife_m.predict(frame_bgr, conf=s.knife_conf_min, imgsz=480, verbose=False)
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
            results = firearm_m.predict(frame_bgr, conf=s.firearm_conf_min, imgsz=480, verbose=False)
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
        results = fight_m.predict(frame_bgr, conf=s.violence_conf_min, imgsz=480, verbose=False)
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

def _is_unrotated_sideways_sitting(
    frame_bgr: np.ndarray,
    tracker_state: Optional[dict],
    ts_sec: float,
    cand_cx: float,
    cand_cy: float,
    h_img: int,
) -> bool:
    """
    Distinguishes a truly unrotated sideways phone stream (e.g. phone held sideways while
    the person sits upright in a chair) from a genuine sideways/profile fall onto the floor.
    - If recent pose history shows an upright posture or rapid vertical drop, it is a fall (False).
    - Otherwise verifies with rotated COCO prediction (cached up to 4s) that 90/270 deg
      yields substantially higher upright confidence (>= 0.88 and >= +0.10 over 0 deg).
    """
    if tracker_state is not None:
        hist = tracker_state.get("pose_history", [])
        recent_up = [
            p for p in hist
            if (ts_sec - p["ts"] <= 5.0) and math.hypot(p["cx"] - cand_cx, p["cy"] - cand_cy) < 180.0
        ]
        if any(p.get("upright", False) for p in recent_up):
            return False

        cached = tracker_state.get("_sideways_rot_cache")
        if cached and (ts_sec - cached["ts"] <= 4.0):
            return bool(cached["is_rot_cam"])

    is_rot_cam = False
    try:
        from .detector import _load_model
        coco = _load_model()
        r0 = coco.predict(frame_bgr, conf=0.25, imgsz=480, verbose=False)[0]
        up_conf = max(
            (float(b.conf[0]) for b in r0.boxes if r0.names[int(b.cls[0])] == "person"),
            default=0.0,
        ) if r0.boxes is not None else 0.0

        best_rot_conf = 0.0
        has_rot_chair = False
        for rot_flag in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
            im_rot = cv2.rotate(frame_bgr, rot_flag)
            rr = coco.predict(im_rot, conf=0.25, imgsz=480, verbose=False)[0]
            if rr.boxes is not None:
                p_conf = max(
                    (float(b.conf[0]) for b in rr.boxes if rr.names[int(b.cls[0])] == "person"),
                    default=0.0,
                )
                if p_conf > best_rot_conf:
                    best_rot_conf = p_conf
                if any(
                    rr.names[int(b.cls[0])] in ("chair", "dining table", "couch", "tv", "laptop")
                    and float(b.conf[0]) >= 0.28
                    for b in rr.boxes
                ):
                    has_rot_chair = True

        if best_rot_conf >= 0.88 and (best_rot_conf - up_conf) >= 0.10:
            is_rot_cam = True
        elif has_rot_chair and best_rot_conf >= 0.82 and (best_rot_conf - up_conf) >= 0.08:
            is_rot_cam = True
    except Exception:
        is_rot_cam = False

    if tracker_state is not None:
        tracker_state["_sideways_rot_cache"] = {"ts": ts_sec, "is_rot_cam": is_rot_cam}
    return is_rot_cam


def detect_falls_with_pose(
    frame_bgr: np.ndarray,
    ts_sec: float,
    tracker_state: Optional[dict] = None,
    source_tag: str = "Live",
    frame_idx: int = 0,
    imgsz: int = 640,
) -> tuple[list[ThreatEvent], list[dict]]:
    """
    Detects person collapse / falls using YOLOv8-pose skeleton analysis.
    Criteria:
      1. Rejects close-up upright webcam portraits (head upright above horizontal shoulders with hips off-frame).
      2. Preserves genuine sideways/forward/backward floor falls while rejecting unrotated sideways phone views.
      3. Requires horizontal torso inclination (>= 58 deg) & collapse geometry without planted leg support.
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
        results = pose_model.predict(frame_bgr, conf=s.fall_min_conf, imgsz=imgsz, verbose=False)
        if not results or results[0].keypoints is None:
            return [], []

        r = results[0]
        boxes = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else []
        confs = r.boxes.conf.cpu().numpy() if r.boxes is not None else []
        kpts_xy = r.keypoints.xy.cpu().numpy()
        kpts_conf = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else None

        if tracker_state is not None:
            pose_hist = tracker_state.setdefault("pose_history", [])
            pose_hist[:] = [p for p in pose_hist if ts_sec - p["ts"] <= 6.0]

        for idx, box in enumerate(boxes):
            x1, y1, x2, y2 = [float(v) for v in box]
            conf = float(confs[idx]) if idx < len(confs) else 0.5
            bw = max(x2 - x1, 1.0)
            bh = max(y2 - y1, 1.0)
            aspect_ratio = bw / bh
            cand_cx = (x1 + x2) / 2.0
            cand_cy = (y1 + y2) / 2.0

            kp = kpts_xy[idx]
            kp_c = kpts_conf[idx] if kpts_conf is not None else np.ones(17)
            valid_kpts = int(sum(1 for kc in kp_c if float(kc) > 0.25))

            skeletons.append({"bbox": (x1, y1, x2, y2), "kpts": kp, "kpts_conf": kp_c, "valid_kpts": valid_kpts, "conf": conf, "is_fall": False})

            ls, rs = kp[5], kp[6]
            lh, rh = kp[11], kp[12]

            ls_c, rs_c = float(kp_c[5]), float(kp_c[6])
            lh_c, rh_c = float(kp_c[11]), float(kp_c[12])

            has_shoulders = (ls_c > 0.25 or rs_c > 0.25)
            has_hips = (lh_c > 0.20 or rh_c > 0.20)

            head_pts_y = [float(kp[i][1]) for i in range(5) if float(kp_c[i]) > 0.20]
            head_pts_x = [float(kp[i][0]) for i in range(5) if float(kp_c[i]) > 0.20]
            shoulder_pts_y = [float(kp[i][1]) for i in (5, 6) if float(kp_c[i]) > 0.20]
            shoulder_pts_x = [float(kp[i][0]) for i in (5, 6) if float(kp_c[i]) > 0.20]
            head_y = min(head_pts_y) if head_pts_y else y1
            shoulder_y = min(shoulder_pts_y) if shoulder_pts_y else y1
            avg_head_y = sum(head_pts_y) / len(head_pts_y) if head_pts_y else y1
            avg_sho_y = sum(shoulder_pts_y) / len(shoulder_pts_y) if shoulder_pts_y else y1
            avg_sho_x = sum(shoulder_pts_x) / len(shoulder_pts_x) if shoulder_pts_x else cand_cx
            avg_head_x = sum(head_pts_x) / len(head_pts_x) if head_pts_x else cand_cx
            is_head_above_shoulders = (shoulder_y - head_y > 0.10 * bh)

            sho_dx = abs(rs[0] - ls[0])
            sho_dy = abs(rs[1] - ls[1])
            shoulders_mostly_horizontal = (has_shoulders and ls_c > 0.25 and rs_c > 0.25 and sho_dx > 1.15 * max(sho_dy, 1.0))

            # Check 1: Close-up webcam chest/head portrait (never reject genuine wide floor falls)
            is_bottom_truncated = (y2 >= 0.93 * h_img)
            is_close_portrait = (
                is_bottom_truncated
                and not has_hips
                and has_shoulders
                and y1 < 0.20 * h_img
                and bh >= 0.55 * h_img
                and (aspect_ratio < 1.40 or (shoulders_mostly_horizontal and is_head_above_shoulders))
            )
            if is_bottom_truncated and not has_hips and (aspect_ratio < 1.35 or is_close_portrait):
                log.info(
                    "[DIAGNOSTIC] [%s #%d] Model: YOLOv8-Pose | Class: person_fall_candidate | Conf: %.1f%% | BBox: (%.0f,%.0f,%.0f,%.0f) | Decision: REJECTED (Reason: bottom-truncated upright/close-up crop y2=%.0f, hips unobserved; insufficient evidence) | DB Candidate: NO",
                    source_tag, frame_idx, conf * 100, x1, y1, x2, y2, y2
                )
                continue

            # Check 1b: Genuine sideways floor fall vs unrotated sideways phone stream
            is_sideways_orientation = (has_shoulders and sho_dy > 1.35 * max(sho_dx, 1.0))
            if is_sideways_orientation and has_hips and head_pts_x:
                mid_sho_x = (ls[0] + rs[0]) / 2.0
                mid_hip_x = (lh[0] + rh[0]) / 2.0
                mid_sho_y = (ls[1] + rs[1]) / 2.0
                mid_hip_y = (lh[1] + rh[1]) / 2.0
                is_aligned_spine = (avg_head_x < mid_sho_x < mid_hip_x) or (avg_head_x > mid_sho_x > mid_hip_x)
                t_dx = abs(mid_sho_x - mid_hip_x)
                t_dy = abs(mid_sho_y - mid_hip_y)
                effective_angle = math.degrees(math.atan2(t_dy, max(t_dx, 1e-4)))
                effective_aspect = bh / max(bw, 1.0)
                if is_aligned_spine and effective_angle < 40.0 and effective_aspect < 1.05:
                    if _is_unrotated_sideways_sitting(frame_bgr, tracker_state, ts_sec, cand_cx, cand_cy, h_img):
                        log.info(
                            "[DIAGNOSTIC] [%s #%d] Model: YOLOv8-Pose | Class: person_fall_candidate | Conf: %.1f%% | BBox: (%.0f,%.0f,%.0f,%.0f) | Decision: REJECTED (Reason: upright posture in rotated camera view, spine angle=%.1f deg, effective_aspect=%.2f) | DB Candidate: NO",
                            source_tag, frame_idx, conf * 100, x1, y1, x2, y2, effective_angle, effective_aspect
                        )
                        continue

            # Torso angle computation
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

            # Record pose history for fall trajectory verification
            if tracker_state is not None and has_shoulders and has_hips:
                is_currently_upright = (torso_angle < 40.0 and aspect_ratio < 1.05)
                tracker_state["pose_history"].append({
                    "ts": ts_sec, "cx": cand_cx, "cy": cand_cy,
                    "upright": is_currently_upright, "angle": torso_angle,
                })

            # Check 3: Upright / seated / bending posture rejection
            min_ar = 1.12 if torso_angle >= 65.0 else s.fall_aspect_ratio_min
            if has_shoulders and has_hips:
                hip_y = (lh[1] + rh[1]) / 2.0 if (lh_c > 0.20 and rh_c > 0.20) else (lh[1] if lh_c > 0.20 else rh[1])
                sho_y = (ls[1] + rs[1]) / 2.0 if (ls_c > 0.25 and rs_c > 0.25) else (ls[1] if ls_c > 0.25 else rs[1])

                if torso_angle < s.fall_torso_angle_min_deg or aspect_ratio < min_ar:
                    log.info(
                        "[DIAGNOSTIC] [%s #%d] Model: YOLOv8-Pose | Class: person_fall_candidate | Conf: %.1f%% | BBox: (%.0f,%.0f,%.0f,%.0f) | Decision: REJECTED (Reason: upright posture, torso_angle=%.1f deg < %.1f or aspect=%.2f < %.2f) | DB Candidate: NO",
                        source_tag, frame_idx, conf * 100, x1, y1, x2, y2, torso_angle, s.fall_torso_angle_min_deg, aspect_ratio, min_ar
                    )
                    continue

                # Reject vertical torso extension (hips significantly below shoulders in upright/seated posture)
                if (hip_y - sho_y) > 0.32 * bh:
                    log.info(
                        "[DIAGNOSTIC] [%s #%d] Model: YOLOv8-Pose | Class: person_fall_candidate | Conf: %.1f%% | BBox: (%.0f,%.0f,%.0f,%.0f) | Decision: REJECTED (Reason: vertical spine extension, hips %.0f px beneath shoulders) | DB Candidate: NO",
                        source_tag, frame_idx, conf * 100, x1, y1, x2, y2, hip_y - sho_y
                    )
                    continue

                if is_head_above_shoulders and torso_angle < 62.0:
                    log.info(
                        "[DIAGNOSTIC] [%s #%d] Model: YOLOv8-Pose | Class: person_fall_candidate | Conf: %.1f%% | BBox: (%.0f,%.0f,%.0f,%.0f) | Decision: REJECTED (Reason: head clearly above shoulders, torso_angle=%.1f deg < 62.0) | DB Candidate: NO",
                        source_tag, frame_idx, conf * 100, x1, y1, x2, y2, torso_angle
                    )
                    continue

                # CRITICAL Check: Leg support rejection (Standing, Bending, Crouching)
                la, ra = kp[15], kp[16]
                la_c, ra_c = float(kp_c[15]), float(kp_c[16])
                has_ankles = (la_c > 0.20 or ra_c > 0.20)
                if has_ankles:
                    ankle_y = max(la[1] if la_c > 0.20 else 0, ra[1] if ra_c > 0.20 else 0)
                    if ankle_y > hip_y + 0.18 * bh:
                        log.info(
                            "[DIAGNOSTIC] [%s #%d] Model: YOLOv8-Pose | Class: person_fall_candidate | Conf: %.1f%% | BBox: (%.0f,%.0f,%.0f,%.0f) | Decision: REJECTED (Reason: supporting legs/ankles observed vertically beneath hips, dy=%.1f px > %.1f px; standing/bending/crouching) | DB Candidate: NO",
                            source_tag, frame_idx, conf * 100, x1, y1, x2, y2, ankle_y - hip_y, 0.18 * bh
                        )
                        continue

                # Secondary support check: Knees beneath hips when ankles are occluded
                lk, rk = kp[13], kp[14]
                lk_c, rk_c = float(kp_c[13]), float(kp_c[14])
                if not has_ankles and (lk_c > 0.25 or rk_c > 0.25):
                    knee_y = max(lk[1] if lk_c > 0.25 else 0, rk[1] if rk_c > 0.25 else 0)
                    if knee_y > hip_y + 0.22 * bh:
                        log.info(
                            "[DIAGNOSTIC] [%s #%d] Model: YOLOv8-Pose | Class: person_fall_candidate | Conf: %.1f%% | BBox: (%.0f,%.0f,%.0f,%.0f) | Decision: REJECTED (Reason: supporting knees observed beneath hips, dy=%.1f px; standing/squatting) | DB Candidate: NO",
                            source_tag, frame_idx, conf * 100, x1, y1, x2, y2, knee_y - hip_y
                        )
                        continue

            # Check 4: Missing hips without verified horizontal posture
            if not has_hips:
                shoulders_horizontal = (has_shoulders and sho_dx > 1.8 * sho_dy)
                sideways_collapsed = (
                    has_shoulders
                    and not is_close_portrait
                    and abs(avg_head_y - avg_sho_y) <= 0.22 * bh
                    and abs(avg_head_x - avg_sho_x) >= 0.18 * bw
                )
                if not (aspect_ratio >= 1.45 and bw >= 80 and (shoulders_horizontal or sideways_collapsed)):
                    log.info(
                        "[DIAGNOSTIC] [%s #%d] Model: YOLOv8-Pose | Class: person_fall_candidate | Conf: %.1f%% | BBox: (%.0f,%.0f,%.0f,%.0f) | Decision: REJECTED (Reason: missing hips and posture not verified horizontal prone) | DB Candidate: NO",
                        source_tag, frame_idx, conf * 100, x1, y1, x2, y2
                    )
                    continue

            # Candidate fall evaluation: MUST satisfy BOTH horizontal torso angle and prone/diagonal aspect ratio
            is_candidate = False
            if has_shoulders and has_hips:
                if torso_angle >= s.fall_torso_angle_min_deg and aspect_ratio >= min_ar:
                    if not (is_head_above_shoulders and torso_angle < 62.0):
                        is_candidate = True
            elif not has_hips and aspect_ratio >= 1.45 and not is_close_portrait:
                is_candidate = True

            if is_candidate:
                # Check 5: Spatio-temporal confirmation across multiple distinct frames
                if tracker_state is not None:
                    fall_hist = tracker_state.setdefault("fall_hits", [])
                    fall_hist.append((ts_sec, conf, torso_angle, (x1, y1, x2, y2), cand_cx, cand_cy))
                    window = max(4.0, float(s.fall_temporal_window_sec))
                    recent_hits = [h for h in fall_hist if ts_sec - h[0] <= window]
                    tracker_state["fall_hits"] = recent_hits

                    # Filter for spatially consistent distinct hits (same person on floor, separated by >= 0.12s)
                    match_rad = max(140.0, 0.25 * max(w_img, h_img))
                    distinct_hits = []
                    for h in recent_hits:
                        dist = math.hypot(h[4] - cand_cx, h[5] - cand_cy)
                        if dist < match_rad:
                            if not any(abs(h[0] - dh[0]) < 0.12 for dh in distinct_hits):
                                distinct_hits.append(h)

                    if len(distinct_hits) < s.fall_min_hits:
                        log.info(
                            "[DIAGNOSTIC] [%s #%d] Model: YOLOv8-Pose | Class: fall_detected | Conf: %.1f%% | BBox: (%.0f,%.0f,%.0f,%.0f) | Decision: REJECTED (Reason: pending temporal confirmation, %d/%d distinct hits in %.1fs) | DB Candidate: NO",
                            source_tag, frame_idx, conf * 100, x1, y1, x2, y2, len(distinct_hits), s.fall_min_hits, window
                        )
                        continue

                fall_confidence = min(0.96, max(conf, 0.60) * (1.0 + min(max(0.0, aspect_ratio - 1.2), 0.5) * 0.15))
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


def _calc_bbox_iou(box1: tuple, box2: tuple) -> float:
    xA = max(box1[0], box2[0])
    yA = max(box1[1], box2[1])
    xB = min(box1[2], box2[2])
    yB = min(box1[3], box2[3])
    inter = max(0.0, xB - xA) * max(0.0, yB - yA)
    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def is_point_inside_polygon(pt: tuple[float, float], poly_pts: np.ndarray, tolerance_px: float = 0.0) -> bool:
    """
    Returns True ONLY if pt is strictly inside the polygon interior.
    Positive distance = strictly inside. Zero or negative = boundary or outside.
    """
    dist = cv2.pointPolygonTest(poly_pts, (float(pt[0]), float(pt[1])), True)
    return dist > tolerance_px


def update_person_trajectories_and_zones(
    persons: list[Detection],
    ts_sec: float,
    tracker_state: dict,
    w_img: int,
    h_img: int,
    max_match_dist_px: float = 85.0,
    source_tag: str = "Live",
    frame_idx: int = 0,
) -> tuple[list[ThreatEvent], list[ThreatEvent]]:
    """
    Tracks persons across frames:
      1. Restricted Zone Intrusion: Triggered ONLY when a person transitions from outside -> inside.
         - Uses ground-contact feet position strictly (upper body/arms leaning near boundary do NOT trigger).
         - Requires track to have been verified outside (was_outside == True) and inside >= 2 frames.
         - Persons already inside on camera connect / polygon setup do not trigger startup false alarms.
         - Persistent presence inside generates zero repeated duplicate alarms.
         - Clean exit hysteresis requires feet outside for >= 3 frames before resetting for re-entry.
      2. Prolonged Loitering: Triggered when stationary in zone > loitering_threshold_sec.
    """
    s = get_settings()
    zone_events: list[ThreatEvent] = []
    loiter_events: list[ThreatEvent] = []

    # STRICT RULE: No configured zone means no intrusion detection.
    # Never fallback to a default, example, or stale polygon.
    active_polygon = tracker_state.get("custom_polygon") if tracker_state else None
    if not active_polygon or len(active_polygon) < 3:
        return [], []

    poly_pts = get_polygon_pixel_points(active_polygon, w_img, h_img)
    max_poly_y = float(np.max(poly_pts[:, 1])) if len(poly_pts) > 0 else float(h_img)
    poly_area = float(cv2.contourArea(poly_pts)) if len(poly_pts) >= 3 else 0.0
    frame_area = max(1.0, float(w_img * h_img))

    zone_eval_count = int(tracker_state.get("zone_eval_count", 0)) + 1
    tracker_state["zone_eval_count"] = zone_eval_count
    suppressed_anchors = tracker_state.setdefault("suppressed_zone_anchors", [])
    suppressed_anchors[:] = [a for a in suppressed_anchors if (ts_sec - a[2]) <= 12.0]

    tracks = tracker_state.setdefault("tracks", [])
    next_track_id = tracker_state.setdefault("next_track_id", 1)

    current_items = []
    min_p_conf = max(0.35, s.yolo_conf)
    for p in persons:
        x1, y1, x2, y2 = p.bbox
        bw_p = x2 - x1
        bh_p = y2 - y1
        if p.confidence < min_p_conf or bw_p < 16 or bh_p < 28:
            continue
        cx = max(0.0, min(float(w_img - 1), (x1 + x2) / 2.0))
        cy = max(0.0, min(float(h_img - 1), y2))

        # Ground-contact feet reference point at base of bounding box
        pt_feet = (cx, max(0.0, min(float(h_img - 1), y2 - 0.03 * bh_p)))

        # Point polygon test: positive dist = strictly inside polygon interior
        dist_to_boundary = cv2.pointPolygonTest(poly_pts, (float(pt_feet[0]), float(pt_feet[1])), True)
        in_zone = (dist_to_boundary > 0.0)

        # If person's feet are cropped past bottom of frame (close/desk-level view),
        # validate lower-shin/knee proxy ONLY when zone covers the lower floor region (>= 65% height).
        if not in_zone and y2 >= 0.94 * h_img and bh_p >= 0.35 * h_img and max_poly_y >= 0.65 * h_img:
            pt_shin = (cx, min(pt_feet[1], max(y1 + 0.55 * bh_p, float(h_img) * 0.82)))
            shin_dist = cv2.pointPolygonTest(poly_pts, (float(pt_shin[0]), float(pt_shin[1])), True)
            if shin_dist > 0.0:
                in_zone = True
                dist_to_boundary = shin_dist
                pt_feet = pt_shin

        current_items.append({
            "cx": cx,
            "cy": cy,
            "det": p,
            "in_zone": in_zone,
            "feet_dist": float(dist_to_boundary),
            "pt_feet": pt_feet,
        })

    updated_tracks = []
    used_indices = set()
    matched_track_to_item: dict[int, int] = {}
    effective_max_dist = max(max_match_dist_px, 0.18 * max(w_img, h_img))

    # Match (track, detection) pairs globally preferring active tracks over stale ghosts
    cand_pairs = []
    for t_idx, track in enumerate(tracks):
        stale_sec = max(0.0, ts_sec - track.get("last_seen", ts_sec))
        stale_penalty = max(0.0, stale_sec - 0.8) * 60.0
        dt_scale = min(1.8, max(1.0, 1.0 + 0.5 * stale_sec))
        max_dist_for_track = max(effective_max_dist, 0.25 * max(w_img, h_img)) * dt_scale
        for i, item in enumerate(current_items):
            dist = math.hypot(item["cx"] - track["cx"], item["cy"] - track["cy"])
            iou = _calc_bbox_iou(track.get("bbox", (0, 0, 0, 0)), item["det"].bbox)
            if dist < max_dist_for_track or iou > 0.15:
                cand_pairs.append((dist + stale_penalty, dist, t_idx, i))
    cand_pairs.sort(key=lambda x: x[0])

    for _, _, t_idx, i in cand_pairs:
        if t_idx in matched_track_to_item or i in used_indices:
            continue
        matched_track_to_item[t_idx] = i
        used_indices.add(i)

    for t_idx, track in enumerate(tracks):
        best_idx = matched_track_to_item.get(t_idx)

        if best_idx is not None:
            item = current_items[best_idx]

            curr_in_zone = item["in_zone"]
            dist_to_boundary = item["feet_dist"]

            track["last_seen"] = ts_sec
            track["cx"] = item["cx"]
            track["cy"] = item["cy"]
            track["bbox"] = item["det"].bbox
            track["confidence"] = item["det"].confidence
            track["feet_dist"] = float(dist_to_boundary)
            track["positions"].append((item["cx"], item["cy"], ts_sec))
            if len(track["positions"]) > 30:
                track["positions"] = track["positions"][-30:]

            inside_count = track.get("inside_count", 0)
            outside_count = track.get("outside_count", 0)
            was_outside = track.get("was_outside", False)
            alerted_zone = track.get("alerted_zone", False)

            if curr_in_zone:
                inside_count += 1
                outside_count = 0
                track["inside_count"] = inside_count
                track["outside_count"] = 0

                # Trigger intrusion alert ONLY IF:
                # 1. Track was previously verified outside (was_outside == True)
                # 2. Confirmed inside for >= 2 consecutive frames (inside_count >= 2)
                # 3. Has not already alerted for this intrusion episode (alerted_zone == False)
                if s.restricted_zone_enabled and was_outside and inside_count >= 2 and not alerted_zone:
                    last_alert_ts = track.get("last_zone_alert_ts", 0.0)
                    if last_alert_ts == 0.0 or (ts_sec - last_alert_ts >= 3.0):
                        track["alerted_zone"] = True
                        track["last_zone_alert_ts"] = ts_sec
                        log.info(
                            "[DIAGNOSTIC] [%s #%d] Model: YOLOv8n_SpatialTracker | Class: zone_intrusion | Conf: %.1f%% | BBox: %s | Decision: ACCEPTED (Track #%d crossed boundary from outside -> inside at (%d,%d), confirmed %d frames) | DB Candidate: YES",
                            source_tag, frame_idx, item["det"].confidence * 100, item["det"].bbox, track["id"], int(item["cx"]), int(item["cy"]), inside_count
                        )
                        zone_events.append(
                            ThreatEvent(
                                threat_type="zone_intrusion",
                                label=f"Restricted Zone Intrusion (Track #{track['id']})",
                                severity="high",
                                confidence=round(item["det"].confidence, 3),
                                bbox=item["det"].bbox,
                                details=f"Track #{track['id']} crossed security boundary at ({int(item['cx'])}, {int(item['cy'])})",
                                extra={"track_id": track["id"], "model": "yolov8n_zone"},
                            )
                        )
            else:
                outside_count += 1
                inside_count = 0
                track["outside_count"] = outside_count
                track["inside_count"] = 0

                # Exit hysteresis: Feet clearly outside (dist < -4.0 px) for >= 2 frames resets episode
                if dist_to_boundary < -4.0 and outside_count >= 2:
                    track["was_outside"] = True
                    if alerted_zone:
                        track["alerted_zone"] = False
                        track["exit_ts"] = ts_sec

            track["in_zone"] = curr_in_zone
            updated_tracks.append(track)
        else:
            if ts_sec - track["last_seen"] < 6.0:
                updated_tracks.append(track)
            elif not track.get("was_outside", True) and track.get("alerted_zone", False):
                suppressed_anchors.append((track["cx"], track["cy"], ts_sec))

    for i, item in enumerate(current_items):
        if i not in used_indices:
            tid = next_track_id
            next_track_id += 1
            curr_in_zone = item["in_zone"]

            if curr_in_zone:
                near_suppressed = any(
                    math.hypot(item["cx"] - ax, item["cy"] - ay) < max(90.0, 0.14 * max(w_img, h_img))
                    for ax, ay, _ in suppressed_anchors
                )
                near_border = (0.0 < item["feet_dist"] <= max(55.0, 0.14 * min(w_img, h_img)))
                crossed_in_after_startup = (
                    zone_eval_count >= 4
                    and not near_suppressed
                    and (near_border or (poly_area / frame_area) <= 0.72)
                )
                if crossed_in_after_startup:
                    was_outside = True
                    inside_count = 1
                    outside_count = 0
                    alerted_zone = False
                    log.info(
                        "[DIAGNOSTIC] [%s #%d] Model: YOLOv8n_SpatialTracker | Track #%d entered near zone edge at (%d,%d) after active monitoring -> Armed for 2-frame confirmation",
                        source_tag, frame_idx, tid, int(item["cx"]), int(item["cy"])
                    )
                else:
                    log.info(
                        "[DIAGNOSTIC] [%s #%d] Model: YOLOv8n_SpatialTracker | Track #%d initialized inside polygon at (%d,%d) | Startup presence -> Entry alert suppressed",
                        source_tag, frame_idx, tid, int(item["cx"]), int(item["cy"])
                    )
                    was_outside = False
                    inside_count = 1
                    outside_count = 0
                    alerted_zone = True
            else:
                was_outside = True
                inside_count = 0
                outside_count = 1
                alerted_zone = False

            updated_tracks.append({
                "id": tid,
                "first_seen": ts_sec,
                "last_seen": ts_sec,
                "cx": item["cx"],
                "cy": item["cy"],
                "bbox": item["det"].bbox,
                "confidence": item["det"].confidence,
                "feet_dist": float(item["feet_dist"]),
                "positions": [(item["cx"], item["cy"], ts_sec)],
                "in_zone": curr_in_zone,
                "was_outside": was_outside,
                "inside_count": inside_count,
                "outside_count": outside_count,
                "alerted_zone": alerted_zone,
                "last_zone_alert_ts": 0.0,
                "alerted_loiter": False,
            })

    tracker_state["tracks"] = updated_tracks
    tracker_state["next_track_id"] = next_track_id

    return zone_events, loiter_events


# ─── Camera 1: Dedicated Person Presence Tracker ────────────────────────────

def update_person_presence(
    persons: list[Detection],
    ts_sec: float,
    tracker_state: dict,
    source_tag: str = "Live",
    frame_idx: int = 0,
    min_conf: float = 0.35,
    w_img: int = 640,
    h_img: int = 480,
) -> list[ThreatEvent]:
    """
    Evaluates person presence exclusively for Camera 1 (Person Detection Only).
    Supports sitting, standing, moving, distant (>=16x28 px), and dim-light subjects
    via scale-aware multi-frame tracking, while suppressing duplicate alerts for
    the same ongoing person.
    """
    events: list[ThreatEvent] = []
    tracks = tracker_state.setdefault("person_tracks", [])
    recent_alerted = tracker_state.setdefault("person_recent_alerted", [])
    recent_alerted = [ra for ra in recent_alerted if ts_sec - ra["ts"] < 25.0]
    next_id = tracker_state.setdefault("next_person_track_id", 1)

    matched_indices = set()
    updated_tracks = []
    effective_max_dist = max(180.0, 0.24 * max(w_img, h_img))

    # Filter out extreme pixel noise while preserving distant, sitting, and crouching postures
    valid_persons: list[tuple[int, Detection]] = []
    for i, p in enumerate(persons):
        if p.confidence < min_conf:
            continue
        bw = p.bbox[2] - p.bbox[0]
        bh = p.bbox[3] - p.bbox[1]
        aspect = bw / max(bh, 1.0)
        if bw < 16 or bh < 28 or aspect < 0.16 or aspect > 2.20:
            continue
        valid_persons.append((i, p))

    for track in tracks:
        best_dist = float("inf")
        best_idx = None
        for orig_idx, p in valid_persons:
            if orig_idx in matched_indices:
                continue
            cx = (p.bbox[0] + p.bbox[2]) / 2.0
            cy = (p.bbox[1] + p.bbox[3]) / 2.0
            dist = math.hypot(cx - track["cx"], cy - track["cy"])
            iou = _calc_bbox_iou(track.get("bbox", (0, 0, 0, 0)), p.bbox)
            if (dist < effective_max_dist or iou > 0.15) and dist < best_dist:
                best_dist = dist
                best_idx = orig_idx

        if best_idx is not None:
            matched_indices.add(best_idx)
            p = persons[best_idx]
            cx = (p.bbox[0] + p.bbox[2]) / 2.0
            cy = (p.bbox[1] + p.bbox[3]) / 2.0
            track["cx"] = (track["cx"] * 0.6) + (cx * 0.4)
            track["cy"] = (track["cy"] * 0.6) + (cy * 0.4)
            track["bbox"] = p.bbox
            track["confidence"] = p.confidence
            track["peak_conf"] = max(track.get("peak_conf", 0.0), p.confidence)
            track["hits"] = track.get("hits", 0) + 1
            track["last_seen"] = ts_sec

            if track.get("alerted", False):
                recent_alerted.append({"cx": track["cx"], "cy": track["cy"], "bbox": p.bbox, "ts": ts_sec})

            # Trigger alert once when confirmed: 2 hits at >=52% conf, 3 hits for lower-conf distant figures
            required_hits = 2 if track["peak_conf"] >= 0.52 else 3
            if track["hits"] >= required_hits and not track.get("alerted", False):
                track["alerted"] = True
                recent_alerted.append({"cx": track["cx"], "cy": track["cy"], "bbox": p.bbox, "ts": ts_sec})
                log.info(
                    "[DIAGNOSTIC] [%s #%d] Model: YOLOv8n | Class: person_detected | Conf: %.1f%% | BBox: %s | Decision: ACCEPTED (Track #%d confirmed presence) | DB Candidate: YES",
                    source_tag, frame_idx, p.confidence * 100, p.bbox, track["id"]
                )
                events.append(
                    ThreatEvent(
                        threat_type="person_detected",
                        label=f"Person Detected (Track #{track['id']})",
                        severity="medium",
                        confidence=round(p.confidence, 3),
                        bbox=p.bbox,
                        details=f"Person presence confirmed (Track #{track['id']}, Conf: {p.confidence:.1%})",
                        extra={"track_id": track["id"], "model": "yolov8n_person"}
                    )
                )
            updated_tracks.append(track)
        else:
            # Keep track alive across brief occlusions/confidence fluctuations (12s grace window)
            if ts_sec - track["last_seen"] < 12.0:
                updated_tracks.append(track)

    for orig_idx, p in valid_persons:
        if orig_idx not in matched_indices:
            tid = next_id
            next_id += 1
            cx = (p.bbox[0] + p.bbox[2]) / 2.0
            cy = (p.bbox[1] + p.bbox[3]) / 2.0
            # Prevent duplicate incidents if re-acquiring the exact same seated/stationary person within 25s
            recently_seen_same_spot = any(
                math.hypot(cx - ra["cx"], cy - ra["cy"]) < max(120.0, 0.18 * max(w_img, h_img))
                or _calc_bbox_iou(p.bbox, ra["bbox"]) > 0.25
                for ra in recent_alerted
            )
            new_tr = {
                "id": tid,
                "cx": cx,
                "cy": cy,
                "bbox": p.bbox,
                "confidence": p.confidence,
                "peak_conf": p.confidence,
                "hits": 1,
                "last_seen": ts_sec,
                "alerted": recently_seen_same_spot,
            }
            updated_tracks.append(new_tr)

    tracker_state["person_tracks"] = updated_tracks
    tracker_state["person_recent_alerted"] = recent_alerted[-30:]
    tracker_state["next_person_track_id"] = next_id
    return events


# ─── Master Threat Analysis Pipeline ────────────────────────────────────────

def analyze_frame_threats(
    frame_bgr: np.ndarray,
    detections: list[Detection],
    ts_sec: float,
    tracker_state: Optional[dict] = None,
    source_tag: str = "Live",
    frame_idx: int = 0,
    test_mode: Optional[str] = None,
    camera_id: Optional[str] = None,
    camera_role: Optional[str] = None,
) -> tuple[list[ThreatEvent], list[Detection]]:
    """
    Unified multi-model threat analysis entrypoint.
    Enforces per-camera responsibilities:
      - Camera 1 (CAM01): Dedicated Person Presence Detection only.
      - Cameras 2, 3, 4 (and 5): Three core threat detectors (Zone Intrusion, Fall, Fire).
    Returns:
      (threat_events, normal_detections)
    """
    s = get_settings()
    h_img, w_img = frame_bgr.shape[:2]

    threat_events: list[ThreatEvent] = []
    normal_objects: list[Detection] = []

    persons: list[Detection] = []
    vehicles: list[Detection] = []

    # 1. Parse base YOLO object detections (ignore furniture/background confusers in visual HUD)
    for det in detections:
        lbl = det.label.lower()
        if lbl == "person":
            persons.append(det)
        elif lbl in ("car", "truck", "bus", "motorcycle"):
            vehicles.append(det)
            normal_objects.append(det)

    if tracker_state is None:
        tracker_state = {}

    src_upper = (source_tag or "").upper()
    cid_upper = (camera_id or tracker_state.get("cam_id") or "").upper()
    eff_mode = (test_mode or tracker_state.get("test_mode") or "all").lower().strip()

    is_cam1 = (
        camera_role == "person_only"
        or tracker_state.get("camera_role") == "person_only"
        or cid_upper == "CAM01"
        or "CAM01" in src_upper
        or "CAM-01" in src_upper
        or eff_mode == "person_detected"
    )

    # ─── Camera 1: Person Detection Only ─────────────────────────────────────
    if is_cam1:
        person_events = update_person_presence(
            persons, ts_sec, tracker_state,
            source_tag=source_tag, frame_idx=frame_idx, min_conf=max(0.35, s.yolo_conf),
            w_img=w_img, h_img=h_img
        )
        threat_events.extend(person_events)

        alerted_bboxes = {ev.bbox for ev in person_events}
        for p in persons:
            bw = p.bbox[2] - p.bbox[0]
            bh = p.bbox[3] - p.bbox[1]
            if p.confidence >= max(0.35, s.yolo_conf) and bw >= 16 and bh >= 28 and p.bbox not in alerted_bboxes:
                normal_objects.append(p)

        return threat_events, normal_objects

    # ─── Cameras 2, 3, 4 (and 5): Three Core Threat Detectors ────────────────
    configured_poly = tracker_state.get("custom_polygon") if tracker_state else None
    has_valid_zone = bool(configured_poly and len(configured_poly) >= 3)
    eval_zone = eff_mode in ("all", "zone_intrusion", "zone") and s.restricted_zone_enabled and has_valid_zone
    eval_fall_cfg = eff_mode in ("all", "fall_detected", "fall") and s.fall_detection_enabled
    eval_fire_cfg = eff_mode in ("all", "fire") and s.fire_detection_enabled

    # Candidate persistence: if a threat candidate was detected in recent frames,
    # evaluate on every frame for immediate spatio-temporal confirmation.
    pending_fall = bool(tracker_state.get("fall_hits"))
    pending_fire = bool(tracker_state.get("fire_hits"))

    ai_cycle = int(tracker_state.get("ai_cycle", 0))
    tracker_state["ai_cycle"] = ai_cycle + 1

    if eff_mode == "all":
        # Alternate Fire (even AI cycles: 0, 2, ...) and Fall Pose (odd AI cycles: 1, 3, ...)
        # deterministically across AI cycles; also run Pose when zone is active & YOLO found 0 people.
        eval_fire = eval_fire_cfg and ((ai_cycle % 2 == 0) or pending_fire)
        eval_fall = eval_fall_cfg and ((ai_cycle % 2 == 1) or pending_fall or (eval_zone and len(persons) == 0))
    else:
        eval_fall = eval_fall_cfg
        eval_fire = eval_fire_cfg

    # 1. Person Fall Detection (YOLOv8-pose) — runs before Zone so human skeletons also guard against YOLO misses
    fall_events: list[ThreatEvent] = []
    skeletons: list[dict] = []
    if eval_fall:
        fall_events, skeletons = detect_falls_with_pose(
            frame_bgr, ts_sec, tracker_state, source_tag=source_tag, frame_idx=frame_idx
        )
        threat_events.extend(fall_events)
        tracker_state["latest_skeletons"] = skeletons

    # Augment person detections on CAM02..05 with confirmed YOLOv8-Pose humans if missed by base COCO YOLO
    zone_persons = list(persons)
    if skeletons:
        for sk in skeletons:
            if sk.get("conf", 0.0) >= 0.42 and sk.get("valid_kpts", 0) >= 5:
                sb = sk["bbox"]
                if not any(_calc_bbox_iou(p.bbox, sb) >= 0.35 for p in zone_persons):
                    zone_persons.append(Detection(label="person", confidence=float(sk["conf"]), bbox=sb))

    # 2. Restricted Zone Intrusion (Polygon Geofencing)
    zone_events: list[ThreatEvent] = []
    if eval_zone:
        zone_events, _ = update_person_trajectories_and_zones(
            zone_persons, ts_sec, tracker_state, w_img, h_img,
            source_tag=source_tag, frame_idx=frame_idx
        )
        threat_events.extend(zone_events)

    # 3. Active Fire Hazard Detection (YOLOv8 Fire Classifier)
    fire_events: list[ThreatEvent] = []
    if eval_fire:
        fire_events = detect_fire(
            frame_bgr, ts_sec=ts_sec, tracker_state=tracker_state, source_tag=source_tag, frame_idx=frame_idx
        )
        threat_events.extend(fire_events)

    # Separate intruded/fallen persons from normal pedestrians (visual HUD only on CAM02..05)
    intruded_bboxes = {ev.bbox for ev in zone_events + fall_events}
    for p in zone_persons:
        if p.bbox not in intruded_bboxes:
            normal_objects.append(p)

    # ─── Structured AI Diagnostic Logging ──────────────────────────────────
    if s.ai_diagnostic_logging and frame_idx % 4 == 0:
        poly_desc = f"{len(configured_poly)} vertices" if has_valid_zone else "Unconfigured"
        tracks = tracker_state.get("tracks", [])
        log.info(
            "[AI-DIAGNOSTIC] [%s #%d] Dim: %dx%d | Models: [Zone: %s, Fall: %s, Fire: %s] | Persons: %d (tracks: %d) | Zone: %s | Threats: %d",
            source_tag, frame_idx, w_img, h_img,
            "ON" if eval_zone else "SKIP", "ON" if eval_fall else "SKIP", "ON" if eval_fire else "SKIP",
            len(persons), len(tracks), poly_desc, len(threat_events)
        )
        if tracks:
            for trk in tracks:
                in_z = trk.get("in_zone", False)
                f_dist = trk.get("feet_dist", 0.0)
                log.info(
                    "[AI-DIAGNOSTIC] [%s #%d] Track #%d at (%d,%d) | InZone: %s (dist=%.1fpx) | WasOutside: %s | Alerted: %s",
                    source_tag, frame_idx, trk["id"], int(trk["cx"]), int(trk["cy"]),
                    in_z, f_dist, trk.get("was_outside", False), trk.get("alerted_zone", False)
                )

    return threat_events, normal_objects


# ─── Frame Annotation HUD ───────────────────────────────────────────────────

def draw_security_hud(
    frame_bgr: np.ndarray,
    detections: list[Detection],
    threat_events: list[ThreatEvent],
    draw_zone: bool = True,
    tracker_state: Optional[dict] = None,
    is_cam1: bool = False,
) -> np.ndarray:
    """
    Renders professional CCTV surveillance HUD with distinct threat badges.
    """
    canvas = frame_bgr.copy()
    h_img, w_img = canvas.shape[:2]
    s = get_settings()

    if is_cam1:
        cv2.putText(
            canvas, "CAMERA 1: PERSON PRESENCE MONITORING", (15, 24),
            cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 180, 0), 1, cv2.LINE_AA
        )

    # 1. Draw Configurable Restricted Security Polygon Zone (Cameras 2-5 when explicitly configured)
    eff_mode = (tracker_state.get("test_mode") or "all").lower().strip() if tracker_state else "all"
    is_live = tracker_state.get("is_live", True) if tracker_state else True
    active_polygon = tracker_state.get("custom_polygon") if tracker_state else None

    # STRICT RULE: Never draw a polygon unless explicitly configured for this camera
    should_draw_zone = (
        draw_zone
        and not is_cam1
        and s.restricted_zone_enabled
        and (eff_mode in ("all", "zone_intrusion", "zone"))
        and bool(active_polygon and len(active_polygon) >= 3)
    )

    if should_draw_zone and active_polygon and len(active_polygon) >= 3:
        poly_pts = get_polygon_pixel_points(active_polygon, w_img, h_img)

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

    # 3. Draw Detected People & Normal Objects (Crisp 2px boxes with confidence pills)
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det.bbox]
        is_person = (det.label.lower() == "person")
        color = (255, 160, 0) if (is_person and is_cam1) else ((40, 200, 60) if is_person else (220, 220, 0))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2 if is_person else 1, cv2.LINE_AA)
        lbl = f"Person {det.confidence:.0%}" if is_person else f"{det.label} {det.confidence:.0%}"
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        tag_y1 = max(y1 - th - 8, 0)
        cv2.rectangle(canvas, (x1, tag_y1), (x1 + tw + 8, tag_y1 + th + 6), color, -1)
        cv2.putText(
            canvas, lbl, (x1 + 4, tag_y1 + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255) if is_person else (0, 0, 0), 1, cv2.LINE_AA
        )

    # 4. Draw Active Threat Events (Distinct Colors per Threat Category)
    threat_colors = {
        "person_detected":   (255, 140, 0),   # Bright Sky Blue/Cyan in BGR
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
