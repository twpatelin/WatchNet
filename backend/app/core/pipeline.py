"""
WatchNet — Video processing pipeline.
Extracts keyframes from uploaded video, runs detection on each,
and saves incidents + evidence frames to the database.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator

import cv2
import numpy as np

from .detector import detect_frame, save_evidence_frame, save_thumbnail, Detection
from ..config import get_settings
from ..database import get_conn

log = logging.getLogger("watchnet.pipeline")


def iter_keyframes(
    video_path: Path,
    sample_every: int = 15,
) -> Generator[tuple[int, float, np.ndarray], None, None]:
    """
    Yield (frame_number, timestamp_sec, frame_bgr) for every Nth frame.
    Args:
        video_path:    Path to the video file
        sample_every:  Analyse every Nth frame (e.g. 15 = 1 frame/sec at 15fps)
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % sample_every == 0:
                ts = frame_idx / fps
                yield frame_idx, ts, frame
            frame_idx += 1
    finally:
        cap.release()


def process_video(video_id: int, video_path: Path) -> dict:
    """
    Main processing entry point.
    - Iterates keyframes
    - Runs YOLO detection
    - Saves evidence frames and incidents for threat detections
    - Updates video status in DB
    Returns a summary dict.
    """
    s = get_settings()
    video_path = Path(video_path)

    log.info("Processing video %d: %s", video_id, video_path.name)

    # Mark as processing
    with get_conn() as conn:
        conn.execute(
            "UPDATE videos SET status='processing' WHERE id=?", (video_id,)
        )
        row = conn.execute(
            "SELECT c.name FROM videos v LEFT JOIN cameras c ON c.id=v.camera_id WHERE v.id=?",
            (video_id,)
        ).fetchone()
        camera_name = (row["name"] if row and row["name"] else "Unknown Camera")

    incidents_created = 0
    frames_processed = 0
    errors = 0

    try:
        for frame_num, ts_sec, frame_bgr in iter_keyframes(video_path, s.sample_every_n_frames):
            frames_processed += 1
            try:
                detections = detect_frame(frame_bgr, conf=s.yolo_conf)
                _handle_detections(
                    video_id=video_id,
                    camera_name=camera_name,
                    frame_num=frame_num,
                    ts_sec=ts_sec,
                    frame_bgr=frame_bgr,
                    detections=detections,
                )
                # Count any incident-generating detections
                for det in detections:
                    threat = s.threat_labels.get(det.label.lower())
                    if threat and threat in s.alert_threat_types:
                        incidents_created += 1
            except Exception as e:
                log.warning("Frame %d processing error: %s", frame_num, e)
                errors += 1

        # Get total frame count from video
        cap = cv2.VideoCapture(str(video_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        duration = total_frames / fps if fps > 0 else 0
        cap.release()

        with get_conn() as conn:
            conn.execute(
                """UPDATE videos
                   SET status='done', processed_at=?, frame_count=?, duration_sec=?
                   WHERE id=?""",
                (datetime.now(tz=timezone.utc).isoformat(), total_frames, duration, video_id),
            )

        log.info(
            "Video %d done — frames_sampled=%d incidents=%d errors=%d",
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


def _handle_detections(
    *,
    video_id: int,
    camera_name: str,
    frame_num: int,
    ts_sec: float,
    frame_bgr: np.ndarray,
    detections: list[Detection],
) -> None:
    """
    For each detection that matches a monitored threat type, save an incident.
    Evidence frame (annotated) and thumbnail are saved to disk.
    """
    s = get_settings()

    for det in detections:
        threat_type = s.threat_labels.get(det.label.lower())
        if threat_type is None:
            continue  # not a monitored class

        # Determine severity
        severity = s.severity_for(det.confidence)

        # Save evidence frame
        timestamp_str = f"{int(ts_sec // 60):02d}m{int(ts_sec % 60):02d}s"
        base_name = f"v{video_id}_f{frame_num}_{threat_type}_{timestamp_str}"
        evidence_rel = f"evidence/{base_name}.jpg"
        thumb_rel = f"thumbnails/{base_name}_thumb.jpg"

        evidence_abs = s.data_dir / evidence_rel
        thumb_abs = s.data_dir / thumb_rel

        # Only save the bounding-box detections that matter for this frame
        relevant_dets = [
            d for d in detections
            if s.threat_labels.get(d.label.lower()) == threat_type
        ]
        save_evidence_frame(frame_bgr, relevant_dets, evidence_abs)
        save_thumbnail(frame_bgr, thumb_abs)

        x1, y1, x2, y2 = det.bbox

        with get_conn() as conn:
            conn.execute(
                """INSERT INTO incidents
                   (video_id, camera_name, threat_type, severity, confidence,
                    frame_number, timestamp_sec, evidence_path, thumbnail_path,
                    bbox_x1, bbox_y1, bbox_x2, bbox_y2)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    video_id, camera_name, threat_type, severity,
                    round(det.confidence, 4), frame_num, round(ts_sec, 2),
                    evidence_rel, thumb_rel,
                    round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1),
                ),
            )
        log.info(
            "Incident: %s (%.0f%%) @ %.1fs in video %d",
            threat_type, det.confidence * 100, ts_sec, video_id,
        )
