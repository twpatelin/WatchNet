"""
WatchNet — Video Processing Pipeline (v2 — Threat Engine Integrated).

Key Workflow:
  1. Validates uploaded video file.
  2. Samples keyframes at configured cadence (default: every N frames).
  3. Executes YOLOv8 object detection.
  4. Runs WatchNet Threat Engine:
     - Distinguishes normal objects from security threats.
     - Detects direct weapons (knife, bat, scissors).
     - Detects environmental threats (flame/fire chromatic anomaly).
     - Detects behavioral events (restricted zone intrusion, loitering, crowd gathering).
  5. Implements event cooldown/deduplication (prevents spamming identical alerts).
  6. Generates high-resolution annotated security HUD evidence frames and thumbnails.
  7. Persists incident records to SQLite with exact timestamps and bounding boxes.
  8. A video with no threats cleanly finishes with 0 incidents (normal activity).
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator, Optional

import cv2
import numpy as np

from .detector import detect_frame, save_thumbnail, Detection
from .threat_engine import analyze_frame_threats, draw_security_hud
from ..config import get_settings
from ..database import get_conn

log = logging.getLogger("watchnet.pipeline")


def iter_keyframes(
    video_path: Path,
    sample_every: int = 15,
) -> Generator[tuple[int, float, np.ndarray], None, None]:
    """
    Yields (frame_number, timestamp_sec, frame_bgr) for every Nth frame.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if frame_idx % sample_every == 0:
                ts = frame_idx / fps
                yield frame_idx, ts, frame
            frame_idx += 1
    finally:
        cap.release()


def process_video(video_id: int, video_path: Path, test_mode: Optional[str] = None) -> dict:
    """
    Analyzes an uploaded video through the WatchNet Threat Detection pipeline.
    """
    s = get_settings()
    video_path = Path(video_path)

    log.info("Processing video %d: %s (explicit test_mode=%s)", video_id, video_path.name, test_mode)

    with get_conn() as conn:
        conn.execute("UPDATE videos SET status='processing' WHERE id=?", (video_id,))
        row = conn.execute(
            """SELECT v.test_mode, c.name, c.restricted_zone
               FROM videos v
               LEFT JOIN cameras c ON c.id=v.camera_id
               WHERE v.id=?""",
            (video_id,),
        ).fetchone()
        camera_name = (row["name"] if row and row["name"] else "Recorded Feed")
        db_test_mode = (row["test_mode"] if row and "test_mode" in row.keys() and row["test_mode"] else "all")
        eff_test_mode = test_mode or db_test_mode

        # Check for explicit custom polygon
        custom_polygon = None
        if row and "restricted_zone" in row.keys() and row["restricted_zone"]:
            try:
                parsed = json.loads(row["restricted_zone"])
                if isinstance(parsed, list) and len(parsed) >= 3:
                    custom_polygon = [(float(p[0]), float(p[1])) for p in parsed]
            except Exception:
                custom_polygon = None

    if test_mode and test_mode != db_test_mode:
        with get_conn() as conn:
            conn.execute("UPDATE videos SET test_mode=? WHERE id=?", (test_mode, video_id))

    incidents_created = 0
    frames_processed = 0
    errors = 0

    # Video-level state tracking
    tracker_state = {
        "is_live": False,
        "custom_polygon": custom_polygon,
        "test_mode": eff_test_mode,
    }
    last_incident_ts = {}  # threat_type -> last_alert_sec

    # For fall testing, run over consecutive frames (step of 4 frames) to capture posture dynamics
    sample_step = 4 if eff_test_mode in ("fall_detected", "fall") else s.sample_every_n_frames

    try:
        for frame_num, ts_sec, frame_bgr in iter_keyframes(video_path, sample_step):
            frames_processed += 1
            try:
                # 1. Detect objects via YOLO
                raw_detections = detect_frame(frame_bgr, conf=s.yolo_conf)

                # 2. Run Threat Engine
                threat_events, normal_objects = analyze_frame_threats(
                    frame_bgr, raw_detections, ts_sec, tracker_state,
                    source_tag=f"Video #{video_id}", frame_idx=frame_num,
                    test_mode=eff_test_mode,
                )

                # 3. For any verified threats, apply cooldown and save incident
                if threat_events:
                    annotated_frame = draw_security_hud(
                        frame_bgr, normal_objects, threat_events,
                        draw_zone=s.restricted_zone_enabled, tracker_state=tracker_state
                    )

                    for ev in threat_events:
                        if ev.threat_type not in s.alert_threat_types:
                            continue

                        # Cooldown check: minimum seconds between alerts for the same threat type
                        last_ts = last_incident_ts.get(ev.threat_type, -999.0)
                        if ts_sec - last_ts < s.incident_cooldown_sec:
                            log.info(
                                "[DIAGNOSTIC] [Video #%d #%d] Model: %s | Class: %s | Conf: %.1f%% | BBox: %s | Decision: REJECTED (Reason: incident cooldown active, %.1fs < %.1fs) | Saved to DB: NO",
                                video_id, frame_num, ev.extra.get("model", ev.threat_type), ev.threat_type, ev.confidence * 100, ev.bbox, ts_sec - last_ts, s.incident_cooldown_sec
                            )
                            continue
                        last_incident_ts[ev.threat_type] = ts_sec

                        # Generate unique evidence file names
                        ts_str = f"{int(ts_sec // 60):02d}m{int(ts_sec % 60):02d}s"
                        base_name = f"v{video_id}_f{frame_num}_{ev.threat_type}_{ts_str}"
                        ev_rel = f"evidence/{base_name}.jpg"
                        th_rel = f"thumbnails/{base_name}_thumb.jpg"

                        ev_abs = s.data_dir / ev_rel
                        th_abs = s.data_dir / th_rel

                        ev_abs.parent.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(ev_abs), annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
                        save_thumbnail(frame_bgr, th_abs)

                        x1, y1, x2, y2 = ev.bbox

                        with get_conn() as conn:
                            cursor = conn.execute(
                                """INSERT INTO incidents
                                   (video_id, camera_name, threat_type, severity, confidence,
                                    frame_number, timestamp_sec, evidence_path, thumbnail_path,
                                    bbox_x1, bbox_y1, bbox_x2, bbox_y2, notes, source)
                                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                                (
                                    video_id, camera_name, ev.threat_type, ev.severity,
                                    round(ev.confidence, 4), frame_num, round(ts_sec, 2),
                                    ev_rel, th_rel,
                                    round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1),
                                    ev.details,
                                    "upload",
                                ),
                            )
                            incident_id = cursor.lastrowid
                        incidents_created += 1
                        log.info(
                            "[DIAGNOSTIC] [Video #%d #%d] Model: %s | Class: %s | Conf: %.1f%% | BBox: %s | Decision: ACCEPTED | Saved to DB: YES (Incident #%d, Evidence: %s)",
                            video_id, frame_num, ev.extra.get("model", ev.threat_type), ev.threat_type, ev.confidence * 100, ev.bbox, incident_id, ev_rel
                        )
            except Exception as e:
                log.warning("Frame %d processing error: %s", frame_num, e)
                errors += 1

        # Calculate video metadata
        cap = cv2.VideoCapture(str(video_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        duration = total_frames / fps if fps > 0 else 0.0
        cap.release()

        with get_conn() as conn:
            conn.execute(
                """UPDATE videos
                   SET status='done', processed_at=?, frame_count=?, duration_sec=?
                   WHERE id=?""",
                (datetime.now(tz=timezone.utc).isoformat(), total_frames, round(duration, 2), video_id),
            )

        log.info(
            "Video %d done — frames_sampled=%d, incidents=%d, errors=%d",
            video_id, frames_processed, incidents_created, errors,
        )
        return {
            "video_id": video_id,
            "frames_sampled": frames_processed,
            "incidents_created": incidents_created,
            "errors": errors,
        }

    except Exception as e:
        log.error("Video %d pipeline failed: %s", video_id, e, exc_info=True)
        with get_conn() as conn:
            conn.execute("UPDATE videos SET status='error' WHERE id=?", (video_id,))
        raise
