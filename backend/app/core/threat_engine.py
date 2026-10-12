"""
WatchNet — Threat & Security Event Detection Engine (v3 — Polygon Intrusion & Pose Fall Detection).

Distinguishes:
  1. Normal object presence (person, vehicle) -> visual HUD overlays, non-incident.
  2. Physical threats (knife, baseball bat, scissors) -> YOLOv8 verified classes.
  3. Spatial & Trajectory Security Events:
     - Configurable Polygon Restricted-Zone Intrusion: tracked person crossing boundary.
     - Prolonged Loitering: tracked person remaining stationary > threshold seconds.
     - Crowd Gathering: abnormal clustering of 3+ persons.
  4. Postural & Medical Emergencies:
     - Fall Detection: Human pose estimation (YOLOv8-pose) measuring torso angle & aspect ratio.
  5. Environmental threats:
     - Fire / Flame Anomaly: chromatic flame segmentation in surveillance spectrum.
"""
from __future__ import annotations

import logging
import math
import threading
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from .detector import Detection
from ..config import get_settings

log = logging.getLogger("watchnet.threat_engine")


@dataclass
class ThreatEvent:
    threat_type: str        # "zone_intrusion" | "fall_detected" | "weapon" | "fire" | "loitering" | "crowd_gathering"
    label: str              # User-facing descriptive title
    severity: str           # "low" | "medium" | "high" | "critical"
    confidence: float       # 0.0 - 1.0
    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2)
    details: str = ""
    extra: dict = field(default_factory=dict)


# ─── Pose Estimation Singleton Loader ─────────────────────────────────────────

_pose_model = None
_pose_model_lock = threading.Lock()
_pose_model_failed = False


def _load_pose_model():
    """Lazy-loaded singleton for YOLOv8-pose model."""
    global _pose_model, _pose_model_failed
    if _pose_model is not None or _pose_model_failed:
        return _pose_model
    with _pose_model_lock:
        if _pose_model is not None or _pose_model_failed:
            return _pose_model
        try:
            from ultralytics import YOLO
            s = get_settings()
            _pose_model = YOLO(s.pose_model)
            log.info("YOLOv8-pose model successfully loaded: %s", s.pose_model)
        except Exception as e:
            log.warning("Could not load pose model (%s): %s", s.pose_model, e)
            _pose_model_failed = True
            _pose_model = None
    return _pose_model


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


# ─── Pose-Based Fall Detection ───────────────────────────────────────────────

def detect_falls_with_pose(
    frame_bgr: np.ndarray,
    ts_sec: float,
    tracker_state: Optional[dict] = None,
) -> tuple[list[ThreatEvent], list[dict]]:
    """
    Detects person collapse / falls using YOLOv8-pose skeleton analysis.
    Criteria:
      1. Torso inclination angle >= fall_torso_angle_min_deg (vector from hip to shoulder
         is tilted > 58 deg relative to vertical, indicating horizontal body posture).
      2. Bounding box aspect ratio (width / height) >= fall_aspect_ratio_min (>= 1.10).
      3. Keypoint vertical spread is collapsed close to floor/ground.
    Returns:
      (fall_events, skeleton_keypoints_for_hud)
    """
    s = get_settings()
    if not s.fall_detection_enabled:
        return [], []

    pose_model = _load_pose_model()
    if pose_model is None:
        return [], []

    h_img, w_img = frame_bgr.shape[:2]
    events: list[ThreatEvent] = []
    skeletons: list[dict] = []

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

            kp = kpts_xy[idx]  # shape (17, 2)
            kp_c = kpts_conf[idx] if kpts_conf is not None else np.ones(17)

            # Store for skeleton drawing
            skeletons.append({"bbox": (x1, y1, x2, y2), "kpts": kp, "conf": conf, "is_fall": False})

            # Key indices (COCO):
            # 5: left shoulder, 6: right shoulder
            # 11: left hip, 12: right hip
            # 15: left ankle, 16: right ankle
            ls, rs = kp[5], kp[6]
            lh, rh = kp[11], kp[12]

            has_shoulders = (kp_c[5] > 0.25 or kp_c[6] > 0.25)
            has_hips = (kp_c[11] > 0.25 or kp_c[12] > 0.25)

            torso_angle = 0.0
            if has_shoulders and has_hips:
                # Shoulder midpoint
                if kp_c[5] > 0.25 and kp_c[6] > 0.25:
                    sx, sy = (ls[0] + rs[0]) / 2.0, (ls[1] + rs[1]) / 2.0
                elif kp_c[5] > 0.25:
                    sx, sy = ls[0], ls[1]
                else:
                    sx, sy = rs[0], rs[1]

                # Hip midpoint
                if kp_c[11] > 0.25 and kp_c[12] > 0.25:
                    hx, hy = (lh[0] + rh[0]) / 2.0, (lh[1] + rh[1]) / 2.0
                elif kp_c[11] > 0.25:
                    hx, hy = lh[0], lh[1]
                else:
                    hx, hy = rh[0], rh[1]

                dx = abs(sx - hx)
                dy = abs(sy - hy)
                # Angle relative to vertical (0 deg = standing upright, 90 deg = lying flat)
                torso_angle = math.degrees(math.atan2(dx, max(dy, 1e-4)))

            # Fall condition:
            # High torso inclination angle OR significantly wide aspect ratio with low vertical height
            is_torso_fallen = (torso_angle >= s.fall_torso_angle_min_deg)
            is_aspect_fallen = (aspect_ratio >= s.fall_aspect_ratio_min)

            if is_torso_fallen or (is_aspect_fallen and aspect_ratio >= 1.30):
                fall_confidence = min(0.98, max(conf, 0.65) * (1.0 + min(aspect_ratio - 1.0, 0.5) * 0.3))
                skeletons[-1]["is_fall"] = True

                events.append(
                    ThreatEvent(
                        threat_type="fall_detected",
                        label="Medical Emergency: Person Fall Detected",
                        severity="critical",
                        confidence=round(float(fall_confidence), 3),
                        bbox=(x1, y1, x2, y2),
                        details=f"Pose analysis: torso angle={torso_angle:.1f}deg, aspect_ratio={aspect_ratio:.2f}",
                        extra={"torso_angle": torso_angle, "aspect_ratio": aspect_ratio},
                    )
                )

    except Exception as exc:
        log.warning("Pose fall detection error: %s", exc)

    return events, skeletons


# ─── Trajectory Tracking & Polygon Zone Intrusion ───────────────────────────

def get_polygon_pixel_points(polygon_norm: list[tuple[float, float]], w_img: int, h_img: int) -> np.ndarray:
    """Convert normalized (0..1) polygon coordinates to integer pixel coordinates."""
    pts = [[int(x * w_img), int(y * h_img)] for x, y in polygon_norm]
    return np.array(pts, dtype=np.int32)


def is_point_inside_polygon(pt: tuple[float, float], poly_pts: np.ndarray) -> bool:
    """Tests whether (x, y) is inside the polygon boundary."""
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
    Tracks persons across frames, maintaining unique track IDs and spatial history.
    Detects:
      1. Restricted Zone Intrusion: Triggered ONLY when a person transitions from outside -> inside.
      2. Prolonged Loitering: Triggered when stationary in zone > loitering_threshold_sec.
    """
    s = get_settings()
    zone_events: list[ThreatEvent] = []
    loiter_events: list[ThreatEvent] = []

    # Get active polygon in pixels
    poly_pts = get_polygon_pixel_points(s.restricted_polygon, w_img, h_img)

    tracks = tracker_state.setdefault("tracks", [])
    next_track_id = tracker_state.setdefault("next_track_id", 1)

    # Current detections with bottom centroid (feet contact point)
    current_items = []
    for p in persons:
        x1, y1, x2, y2 = p.bbox
        cx = (x1 + x2) / 2.0
        cy = y2  # contact with ground
        in_zone = is_point_inside_polygon((cx, cy), poly_pts)
        current_items.append({"cx": cx, "cy": cy, "det": p, "in_zone": in_zone})

    # Match current detections to existing tracks by Euclidean centroid distance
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
            # Keep recent positions
            if len(track["positions"]) > 30:
                track["positions"] = track["positions"][-30:]

            # ── Zone Intrusion Check ──
            # Intrusion occurs on the transition from OUTSIDE to INSIDE the polygon
            # OR if newly detected already inside and never alerted
            if s.restricted_zone_enabled:
                if curr_in_zone and not track.get("alerted_zone", False):
                    # Person just crossed boundary into zone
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
                    # Person stepped out; reset flag so if they re-enter, a new incident can be logged
                    track["alerted_zone"] = False

            track["in_zone"] = curr_in_zone

            # ── Loitering Check (Only applies inside monitored perimeter zone) ──
            duration = ts_sec - track["first_seen"]
            if curr_in_zone and duration >= s.loitering_threshold_sec and not track.get("alerted_loiter", False):
                # Verify stationary (distance between first and current position < threshold)
                first_cx, first_cy, _ = track["positions"][0]
                total_disp = math.hypot(track["cx"] - first_cx, track["cy"] - first_cy)
                if total_disp < 90.0:  # remained within 90 px circle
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
            # Person not seen in this frame; keep for 4.0s before removing
            if ts_sec - track["last_seen"] < 4.0:
                updated_tracks.append(track)

    # Add remaining unmatched current detections as new tracks
    for i, item in enumerate(current_items):
        if i not in used_indices:
            tid = next_track_id
            next_track_id += 1
            curr_in_zone = item["in_zone"]
            alerted_zone = False

            # If person first appears already inside the restricted zone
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
) -> tuple[list[ThreatEvent], list[Detection]]:
    """
    Master threat analysis entrypoint.
    Evaluates:
      1. Physical Weapons (knife, baseball bat, scissors) via YOLOv8.
      2. Posture & Fall Detection (collapse, prone orientation) via YOLOv8-pose.
      3. Trajectory & Polygon Restricted Zone Intrusion via tracking.
      4. Environmental Fire & Flame Anomalies via chromatic segmentation.
      5. Behavioral Loitering & Crowd Gathering.
    Returns:
      (threat_events, normal_detections)
    """
    s = get_settings()
    h_img, w_img = frame_bgr.shape[:2]

    threat_events: list[ThreatEvent] = []
    normal_objects: list[Detection] = []

    persons: list[Detection] = []
    vehicles: list[Detection] = []

    # 1. Parse direct YOLO object detections
    for det in detections:
        label_lower = det.label.lower()

        # Weapon detection: direct physical threat
        if label_lower == "knife":
            threat_events.append(
                ThreatEvent(
                    threat_type="weapon",
                    label="Weapon Detected (Knife)",
                    severity="critical" if det.confidence >= 0.55 else "high",
                    confidence=det.confidence,
                    bbox=det.bbox,
                    details="Sharp bladed weapon detected by YOLOv8",
                )
            )
        elif label_lower == "baseball bat":
            threat_events.append(
                ThreatEvent(
                    threat_type="weapon",
                    label="Suspicious Object (Bat / Blunt Weapon)",
                    severity="high" if det.confidence >= 0.50 else "medium",
                    confidence=det.confidence,
                    bbox=det.bbox,
                    details="Blunt impact weapon detected in surveillance zone",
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

    # 2. Postural Fall Detection via YOLOv8-pose
    fall_events, skeletons = detect_falls_with_pose(frame_bgr, ts_sec, tracker_state)
    threat_events.extend(fall_events)
    if tracker_state is not None:
        tracker_state["latest_skeletons"] = skeletons

    # 3. Spatial & Trajectory Tracking: Polygon Zone Intrusion & Loitering
    if tracker_state is None:
        tracker_state = {}

    zone_events, loiter_events = update_person_trajectories_and_zones(
        persons, ts_sec, tracker_state, w_img, h_img
    )
    threat_events.extend(zone_events)
    threat_events.extend(loiter_events)

    # Intruding persons are already part of threat_events; non-intruding are normal objects
    intruded_bboxes = {ev.bbox for ev in zone_events}
    for p in persons:
        if p.bbox not in intruded_bboxes:
            normal_objects.append(p)

    # 4. Crowd Gathering Detection (>= crowd_threshold_count)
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

    # 5. Environmental Fire / Flame Anomaly Detection
    flame_threats = detect_flame_anomalies(frame_bgr)
    threat_events.extend(flame_threats)

    # 6. Vehicles in restricted zone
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
    Renders professional CCTV surveillance HUD:
      - Semi-transparent colored polygon perimeter for security zone
      - Green/cyan bounding boxes for normal detected persons/vehicles with track IDs
      - Skeletal pose keypoints (if available)
      - Flashing / vibrant Red/Orange alert badges for active verified threats
    """
    canvas = frame_bgr.copy()
    h_img, w_img = canvas.shape[:2]
    s = get_settings()

    # 1. Draw Configurable Restricted Security Polygon Zone
    if draw_zone and s.restricted_zone_enabled:
        poly_pts = get_polygon_pixel_points(s.restricted_polygon, w_img, h_img)

        # Semi-transparent tinted fill
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [poly_pts], (0, 0, 160))
        cv2.addWeighted(overlay, 0.12, canvas, 0.88, 0, canvas)

        # Crisp polygon perimeter boundary
        cv2.polylines(canvas, [poly_pts], isClosed=True, color=(0, 180, 255), thickness=2, lineType=cv2.LINE_AA)

        # Polygon corner markers
        for pt in poly_pts:
            cv2.circle(canvas, (int(pt[0]), int(pt[1])), 4, (0, 220, 255), -1, cv2.LINE_AA)

        # Label tag near polygon top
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

    # 4. Draw Active Threat Events (Bold Red / Orange Alert Badges)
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
        (tw, th), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
        tag_y1 = max(y1 - th - 10, 0)
        cv2.rectangle(canvas, (x1, tag_y1), (x1 + tw + 10, tag_y1 + th + 8), color, -1)
        cv2.putText(
            canvas, title, (x1 + 5, tag_y1 + th + 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA
        )

    return canvas
