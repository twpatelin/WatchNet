"""
WatchNet — Threat & Security Event Detection Engine.

Distinguishes:
  1. Normal object presence (person, vehicle) -> visual HUD overlays, non-incident.
  2. Direct physical threats (knife, baseball bat, scissors) -> YOLOv8 verified classes.
  3. Behavioral & spatial security events:
     - Restricted Zone Intrusion: person entering designated security area.
     - Prolonged Loitering: person remaining stationary > threshold seconds.
     - Crowd Gathering: abnormal clustering of 3+ persons.
  4. Environmental threats:
     - Fire / Flame Anomaly: chromatic flame segmentation in surveillance spectrum.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .detector import Detection
from ..config import get_settings


@dataclass
class ThreatEvent:
    threat_type: str        # "weapon" | "fire" | "zone_intrusion" | "loitering" | "crowd_gathering"
    label: str              # User-facing descriptive title
    severity: str           # "low" | "medium" | "high" | "critical"
    confidence: float       # 0.0 - 1.0
    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2)
    details: str = ""


# ─── Flame & Fire Anomaly Detector ──────────────────────────────────────────

def detect_flame_anomalies(frame_bgr: np.ndarray) -> list[ThreatEvent]:
    """
    Detect active flame/fire regions using chromatic and luminance segmentation.
    Flames exhibit dominant red spectrum (R > 170, R > G > B), high saturation
    in orange/yellow/red hues (HSV H: 0-28, S > 60, V > 175).
    """
    s = get_settings()
    if not s.fire_detection_enabled:
        return []

    h_img, w_img = frame_bgr.shape[:2]
    total_pixels = h_img * w_img

    # HSV color thresholding for flame hues
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    lower_flame = np.array([0, 60, 175], dtype=np.uint8)
    upper_flame = np.array([28, 255, 255], dtype=np.uint8)
    hsv_mask = cv2.inRange(hsv, lower_flame, upper_flame)

    # RGB chrominance check (R channel dominant over G and B)
    b, g, r = cv2.split(frame_bgr)
    rgb_rule = (r > 170) & (r > g) & (g >= b)
    combined = cv2.bitwise_and(hsv_mask, hsv_mask, mask=rgb_rule.astype(np.uint8) * 255)

    # Smooth out noise
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    events: list[ThreatEvent] = []

    min_area = total_pixels * 0.003   # at least 0.3% of camera resolution
    max_area = total_pixels * 0.40    # ignore massive screen flash / sunlight

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if min_area <= area <= max_area:
            x, y, w, h = cv2.boundingRect(cnt)
            # Flame confidence based on brightness and area
            conf = min(0.96, round(0.72 + (area / total_pixels) * 5.0, 2))
            events.append(
                ThreatEvent(
                    threat_type="fire",
                    label="Fire / Flame Anomaly Detected",
                    severity="critical",
                    confidence=conf,
                    bbox=(float(x), float(y), float(x + w), float(y + h)),
                    details=f"Flame chromatic signature: {int(area)} px area",
                )
            )

    return events


# ─── Multi-Frame Centroid Tracker for Loitering ─────────────────────────────

def update_loitering_tracker(
    persons: list[Detection],
    ts_sec: float,
    tracker_state: dict,
    loiter_threshold_sec: float = 8.0,
    max_dist_px: float = 65.0,
) -> list[ThreatEvent]:
    """
    Track person positions across sampled frames to detect prolonged loitering.
    If a person stays within max_dist_px for >= loiter_threshold_sec, trigger alert.
    """
    events: list[ThreatEvent] = []
    tracks = tracker_state.setdefault("tracks", [])

    current_centroids = []
    for p in persons:
        x1, y1, x2, y2 = p.bbox
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        current_centroids.append((cx, cy, p))

    # Match each current detection to closest existing track
    updated_tracks = []
    used_indices = set()

    for track in tracks:
        best_dist = float("inf")
        best_idx = None
        for i, (cx, cy, p) in enumerate(current_centroids):
            if i in used_indices:
                continue
            dist = math.hypot(cx - track["cx"], cy - track["cy"])
            if dist < best_dist and dist < max_dist_px:
                best_dist = dist
                best_idx = i

        if best_idx is not None:
            cx, cy, p = current_centroids[best_idx]
            used_indices.add(best_idx)
            duration = ts_sec - track["first_seen"]
            track["last_seen"] = ts_sec
            track["cx"] = (track["cx"] * 0.7) + (cx * 0.3)
            track["cy"] = (track["cy"] * 0.7) + (cy * 0.3)
            track["bbox"] = p.bbox
            track["confidence"] = p.confidence

            # Check if duration meets loitering threshold
            if duration >= loiter_threshold_sec and not track.get("alerted", False):
                track["alerted"] = True
                events.append(
                    ThreatEvent(
                        threat_type="loitering",
                        label=f"Prolonged Loitering ({int(duration)}s)",
                        severity="medium",
                        confidence=round(p.confidence, 3),
                        bbox=p.bbox,
                        details=f"Person stationary in zone for {duration:.1f} seconds",
                    )
                )
            updated_tracks.append(track)
        else:
            # Person disappeared; keep track if recent (< 5s), otherwise purge
            if ts_sec - track["last_seen"] < 5.0:
                updated_tracks.append(track)

    # Add remaining unmatched current detections as new tracks
    for i, (cx, cy, p) in enumerate(current_centroids):
        if i not in used_indices:
            updated_tracks.append({
                "first_seen": ts_sec,
                "last_seen": ts_sec,
                "cx": cx,
                "cy": cy,
                "bbox": p.bbox,
                "confidence": p.confidence,
                "alerted": False,
            })

    tracker_state["tracks"] = updated_tracks
    return events


# ─── Master Threat Analysis Pipeline ────────────────────────────────────────

def analyze_frame_threats(
    frame_bgr: np.ndarray,
    detections: list[Detection],
    ts_sec: float,
    tracker_state: Optional[dict] = None,
) -> tuple[list[ThreatEvent], list[Detection]]:
    """
    Evaluates all detections and frame features:
      - Direct weapons (knife, bat, scissors)
      - Fire/flame anomalies
      - Restricted zone intrusion (person or vehicle inside security perimeter)
      - Loitering & Crowd gathering
    Returns:
      (threat_events, normal_detections)
    """
    s = get_settings()
    h_img, w_img = frame_bgr.shape[:2]

    threat_events: list[ThreatEvent] = []
    normal_objects: list[Detection] = []

    persons: list[Detection] = []
    vehicles: list[Detection] = []

    # 1. Inspect direct YOLO object classes
    for det in detections:
        label_lower = det.label.lower()

        # Weapon detection: direct threat
        if label_lower == "knife":
            threat_events.append(
                ThreatEvent(
                    threat_type="weapon",
                    label="Weapon Detected (Knife)",
                    severity="critical" if det.confidence >= 0.60 else "high",
                    confidence=det.confidence,
                    bbox=det.bbox,
                    details="Sharp weapon classified by YOLOv8",
                )
            )
        elif label_lower == "baseball bat":
            threat_events.append(
                ThreatEvent(
                    threat_type="weapon",
                    label="Suspicious Object (Bat / Blunt Weapon)",
                    severity="high" if det.confidence >= 0.55 else "medium",
                    confidence=det.confidence,
                    bbox=det.bbox,
                    details="Blunt impact object in surveillance sector",
                )
            )
        elif label_lower == "scissors":
            threat_events.append(
                ThreatEvent(
                    threat_type="weapon",
                    label="Potential Weapon (Sharp Tool)",
                    severity="medium",
                    confidence=det.confidence,
                    bbox=det.bbox,
                    details="Sharp pointed tool classified by YOLOv8",
                )
            )
        elif label_lower == "person":
            persons.append(det)
        elif label_lower in ("car", "truck", "bus", "motorcycle"):
            vehicles.append(det)
        else:
            normal_objects.append(det)

    # 2. Environmental Fire Anomaly Detection
    flame_threats = detect_flame_anomalies(frame_bgr)
    threat_events.extend(flame_threats)

    # 3. Spatial Analysis: Restricted Security Zone Intrusion
    # Zone bounding box in pixels:
    zx1 = s.restricted_zone_box[0] * w_img
    zy1 = s.restricted_zone_box[1] * h_img
    zx2 = s.restricted_zone_box[2] * w_img
    zy2 = s.restricted_zone_box[3] * h_img

    intruding_persons = []
    for p in persons:
        px1, py1, px2, py2 = p.bbox
        # Centroid of person base (feet on ground)
        cx = (px1 + px2) / 2.0
        cy = py2

        if s.restricted_zone_enabled and (zx1 <= cx <= zx2) and (zy1 <= cy <= zy2):
            intruding_persons.append(p)
            threat_events.append(
                ThreatEvent(
                    threat_type="zone_intrusion",
                    label="Restricted Zone Intrusion",
                    severity="high",
                    confidence=round(p.confidence, 3),
                    bbox=p.bbox,
                    details=f"Person entered perimeter at ({int(cx)}, {int(cy)})",
                )
            )
        else:
            normal_objects.append(p)

    # 4. Crowd Gathering Detection
    if len(persons) >= s.crowd_threshold_count:
        # Compute combined bounding box for the crowd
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
                details=f"{len(persons)} persons concentrated in monitoring area",
            )
        )

    # 5. Prolonged Loitering Detection
    if tracker_state is not None and persons:
        loiter_events = update_loitering_tracker(
            persons, ts_sec, tracker_state,
            loiter_threshold_sec=s.loitering_threshold_sec,
        )
        threat_events.extend(loiter_events)

    # Non-intruding vehicles are normal traffic objects
    for v in vehicles:
        vx1, vy1, vx2, vy2 = v.bbox
        vcx = (vx1 + vx2) / 2.0
        vcy = (vy1 + vy2) / 2.0
        if s.restricted_zone_enabled and (zx1 <= vcx <= zx2) and (zy1 <= vcy <= zy2):
            threat_events.append(
                ThreatEvent(
                    threat_type="vehicle_intrusion",
                    label="Unauthorized Vehicle in Zone",
                    severity="medium",
                    confidence=v.confidence,
                    bbox=v.bbox,
                    details=f"{v.label} in pedestrian/secured zone",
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
) -> np.ndarray:
    """
    Renders professional CCTV surveillance HUD:
      - Dashed/colored perimeter security zone
      - Green/cyan bounding boxes for normal detected persons/vehicles
      - Flashing / vibrant Red/Orange bounding boxes + badges for active threats
    """
    canvas = frame_bgr.copy()
    h_img, w_img = canvas.shape[:2]
    s = get_settings()

    # 1. Draw Restricted Security Perimeter Zone
    if draw_zone and s.restricted_zone_enabled:
        zx1 = int(s.restricted_zone_box[0] * w_img)
        zy1 = int(s.restricted_zone_box[1] * h_img)
        zx2 = int(s.restricted_zone_box[2] * w_img)
        zy2 = int(s.restricted_zone_box[3] * h_img)

        # Draw semi-transparent zone overlay
        overlay = canvas.copy()
        cv2.rectangle(overlay, (zx1, zy1), (zx2, zy2), (0, 0, 180), -1)
        cv2.addWeighted(overlay, 0.08, canvas, 0.92, 0, canvas)
        cv2.rectangle(canvas, (zx1, zy1), (zx2, zy2), (0, 160, 255), 1, cv2.LINE_AA)
        cv2.putText(
            canvas, "RESTRICTED SECURITY ZONE",
            (zx1 + 8, zy1 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
            (0, 180, 255), 1, cv2.LINE_AA
        )

    # 2. Draw Normal Objects (Green / Cyan - Non Threatening)
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det.bbox]
        color = (255, 180, 0) if det.label == "person" else (220, 220, 0)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
        lbl = f"{det.label} {det.confidence:.0%}"
        cv2.putText(
            canvas, lbl, (x1, max(y1 - 6, 12)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA
        )

    # 3. Draw Active Threat Events (Bold Red / Orange Alert Badges)
    sev_colors = {
        "critical": (0, 0, 255),       # Bright Red
        "high":     (0, 100, 255),     # Deep Orange
        "medium":   (0, 200, 255),     # Amber / Yellow
        "low":      (255, 150, 0),     # Cyan
    }

    for ev in threat_events:
        x1, y1, x2, y2 = [int(v) for v in ev.bbox]
        color = sev_colors.get(ev.severity, (0, 0, 255))

        # Prominent alert rectangle
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

        # Header tag background
        title = f"! {ev.label.upper()} ({ev.confidence:.0%})"
        (tw, th), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        tag_y1 = max(y1 - th - 10, 0)
        cv2.rectangle(canvas, (x1, tag_y1), (x1 + tw + 10, tag_y1 + th + 8), color, -1)
        cv2.putText(
            canvas, title, (x1 + 5, tag_y1 + th + 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA
        )

    return canvas
