"""
WatchNet — Live Camera Monitoring.

Architecture:
  - Each camera runs in its own background thread (CameraWorker).
  - Android phones: OpenCV reads the MJPEG stream URL (IP Webcam app).
  - Laptop webcam: browser captures frames via getUserMedia and POSTs
    them to /api/live/{cam_id}/frame as JPEG bytes.
  - Each sampled frame is sent through the shared YOLO detector.
  - Detections that match alert_threat_types create incident records.
  - Frontend subscribes to /api/live/{cam_id}/ws (WebSocket) to receive
    real-time status + detection events.

No duplicate model loading — detector.py already holds the global singleton.
"""
from __future__ import annotations

import base64
import io
import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .detector import detect_frame, save_evidence_frame, save_thumbnail, Detection
from ..config import get_settings
from ..database import get_conn

log = logging.getLogger("watchnet.live")

# ─── Camera state ────────────────────────────────────────────────────────────

@dataclass
class CameraStatus:
    cam_id: str
    name: str
    source_type: str          # "rtsp" | "webcam_push"
    source_url: str           # URL for RTSP / empty for webcam_push
    running: bool = False
    connected: bool = False
    error: Optional[str] = None
    fps_actual: float = 0.0
    frame_count: int = 0
    last_frame_ts: float = 0.0
    last_detection_ts: float = 0.0
    # Latest annotated JPEG bytes (for /api/live/{cam_id}/snapshot)
    latest_jpeg: Optional[bytes] = None
    latest_jpeg_lock: threading.Lock = field(default_factory=threading.Lock)


# Registry: cam_id → CameraStatus
_cameras: dict[str, CameraStatus] = {}
_cameras_lock = threading.Lock()

# Per-camera WS subscriber queues: cam_id → list of queue.Queue
_ws_subscribers: dict[str, list[queue.Queue]] = {}
_ws_lock = threading.Lock()


def _broadcast(cam_id: str, msg: dict) -> None:
    """Push a message to all WebSocket subscribers for this camera."""
    with _ws_lock:
        subs = _ws_subscribers.get(cam_id, [])
        dead = []
        for q in subs:
            try:
                q.put_nowait(msg)
            except queue.Full:
                dead.append(q)
        for q in dead:
            subs.remove(q)


def subscribe(cam_id: str) -> queue.Queue:
    q: queue.Queue = queue.Queue(maxsize=50)
    with _ws_lock:
        _ws_subscribers.setdefault(cam_id, []).append(q)
    return q


def unsubscribe(cam_id: str, q: queue.Queue) -> None:
    with _ws_lock:
        subs = _ws_subscribers.get(cam_id, [])
        if q in subs:
            subs.remove(q)


# ─── Detection helper ────────────────────────────────────────────────────────

def _process_frame(
    cam_id: str,
    cam_name: str,
    db_camera_id: int,
    frame_bgr: np.ndarray,
    frame_idx: int,
    ts: float,
) -> list[dict]:
    """
    Run YOLO on a single frame, save incidents, return detection dicts.
    Reuses the shared singleton model from detector.py.
    """
    s = get_settings()
    detections = detect_frame(frame_bgr, conf=s.yolo_conf)

    incident_dicts = []
    for det in detections:
        threat_type = s.threat_labels.get(det.label.lower())
        if threat_type is None:
            continue

        severity = s.severity_for(det.confidence)
        ts_str = f"{int(ts // 60):02d}m{int(ts % 60):02d}s"
        base_name = f"cam{cam_id}_f{frame_idx}_{threat_type}_{ts_str}"
        evidence_rel = f"evidence/{base_name}.jpg"
        thumb_rel = f"thumbnails/{base_name}_thumb.jpg"

        evidence_abs = s.data_dir / evidence_rel
        thumb_abs = s.data_dir / thumb_rel

        relevant = [d for d in detections if s.threat_labels.get(d.label.lower()) == threat_type]
        save_evidence_frame(frame_bgr, relevant, evidence_abs)
        save_thumbnail(frame_bgr, thumb_abs)

        x1, y1, x2, y2 = det.bbox

        # Only create incident DB record if it's an alert-type threat
        incident_id = None
        if threat_type in s.alert_threat_types:
            with get_conn() as conn:
                conn.execute(
                    """INSERT INTO incidents
                       (camera_name, threat_type, severity, confidence,
                        frame_number, timestamp_sec, evidence_path, thumbnail_path,
                        bbox_x1, bbox_y1, bbox_x2, bbox_y2)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        cam_name, threat_type, severity,
                        round(det.confidence, 4), frame_idx, round(ts, 2),
                        evidence_rel, thumb_rel,
                        round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1),
                    ),
                )
                incident_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]

        inc = {
            "type": "detection",
            "cam_id": cam_id,
            "threat_type": threat_type,
            "severity": severity,
            "confidence": round(det.confidence, 3),
            "label": det.label,
            "bbox": [round(x1), round(y1), round(x2), round(y2)],
            "ts": round(ts, 2),
            "evidence_path": evidence_rel,
            "incident_id": incident_id,
        }
        incident_dicts.append(inc)
        log.info("Live incident: %s %.0f%% cam=%s t=%.1fs", threat_type, det.confidence * 100, cam_id, ts)

    return incident_dicts


# ─── RTSP / IP Camera worker thread ─────────────────────────────────────────

def _make_annotated_jpeg(frame_bgr: np.ndarray, detections: list[Detection]) -> bytes:
    """Draw bounding boxes and return JPEG bytes for the snapshot endpoint."""
    from .detector import draw_detections
    annotated = draw_detections(frame_bgr.copy(), detections)
    ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return bytes(buf) if ok else b""


class RtspWorker(threading.Thread):
    """
    Reads an MJPEG/RTSP stream via OpenCV, samples frames at ~1fps for
    detection, and pushes annotated snapshots + events to WebSocket subscribers.
    """

    DETECT_INTERVAL_SEC = 2.0   # run YOLO at most once every 2s per camera
    RECONNECT_DELAY_SEC = 5.0

    def __init__(self, status: CameraStatus, db_camera_id: int):
        super().__init__(daemon=True, name=f"rtsp-{status.cam_id}")
        self.status = status
        self.db_camera_id = db_camera_id

    def run(self) -> None:
        s = self.status
        log.info("RTSP worker started: %s → %s", s.cam_id, s.source_url)
        frame_idx = 0
        start_ts = time.monotonic()

        while s.running:
            cap = cv2.VideoCapture(s.source_url)
            if not cap.isOpened():
                s.connected = False
                s.error = f"Cannot open stream: {s.source_url}"
                _broadcast(s.cam_id, {"type": "status", "cam_id": s.cam_id,
                                      "connected": False, "error": s.error})
                log.warning("Cannot open: %s — retry in %ds", s.source_url, self.RECONNECT_DELAY_SEC)
                time.sleep(self.RECONNECT_DELAY_SEC)
                continue

            s.connected = True
            s.error = None
            _broadcast(s.cam_id, {"type": "status", "cam_id": s.cam_id, "connected": True, "error": None})
            log.info("Stream connected: %s", s.cam_id)

            last_detect = 0.0

            try:
                while s.running:
                    ok, frame = cap.read()
                    if not ok:
                        log.warning("Stream read failed: %s", s.cam_id)
                        break

                    now = time.monotonic()
                    ts = now - start_ts
                    frame_idx += 1
                    s.frame_count = frame_idx
                    s.last_frame_ts = now

                    detections: list[Detection] = []

                    # Rate-limited detection
                    if now - last_detect >= self.DETECT_INTERVAL_SEC:
                        last_detect = now
                        try:
                            from .detector import detect_frame as _df
                            raw_dets = _df(frame)
                            detections = raw_dets
                            events = _process_frame(
                                s.cam_id, s.name, self.db_camera_id,
                                frame, frame_idx, ts,
                            )
                            if events:
                                s.last_detection_ts = now
                                for ev in events:
                                    _broadcast(s.cam_id, ev)
                        except Exception as e:
                            log.warning("Detection error on %s: %s", s.cam_id, e)

                    # Update latest JPEG snapshot
                    jpeg = _make_annotated_jpeg(frame, detections)
                    with s.latest_jpeg_lock:
                        s.latest_jpeg = jpeg

                    # Compute FPS (rolling over last 30 frames)
                    if frame_idx % 30 == 0:
                        elapsed = now - start_ts
                        s.fps_actual = round(frame_idx / elapsed, 1) if elapsed > 0 else 0

                    # Push periodic heartbeat every ~2s
                    if frame_idx % 30 == 0:
                        _broadcast(s.cam_id, {
                            "type": "heartbeat",
                            "cam_id": s.cam_id,
                            "frame": frame_idx,
                            "fps": s.fps_actual,
                            "ts": round(ts, 1),
                        })

            finally:
                cap.release()
                if s.running:
                    s.connected = False
                    s.error = "Stream disconnected — reconnecting…"
                    _broadcast(s.cam_id, {"type": "status", "cam_id": s.cam_id,
                                          "connected": False, "error": s.error})
                    time.sleep(self.RECONNECT_DELAY_SEC)

        s.running = False
        s.connected = False
        _broadcast(s.cam_id, {"type": "status", "cam_id": s.cam_id,
                               "connected": False, "error": "Camera stopped"})
        log.info("RTSP worker stopped: %s", s.cam_id)


# ─── Public API ─────────────────────────────────────────────────────────────

def get_all_cameras() -> list[dict]:
    with _cameras_lock:
        result = []
        for cam_id, st in _cameras.items():
            result.append({
                "cam_id": cam_id,
                "name": st.name,
                "source_type": st.source_type,
                "source_url": st.source_url,
                "running": st.running,
                "connected": st.connected,
                "error": st.error,
                "fps": st.fps_actual,
                "frame_count": st.frame_count,
            })
    return result


def start_camera(cam_id: str, name: str, source_type: str,
                 source_url: str, db_camera_id: int) -> dict:
    with _cameras_lock:
        existing = _cameras.get(cam_id)
        if existing and existing.running:
            return {"ok": False, "error": "Camera already running"}

        st = CameraStatus(
            cam_id=cam_id,
            name=name,
            source_type=source_type,
            source_url=source_url,
            running=True,
        )
        _cameras[cam_id] = st

    if source_type == "rtsp":
        worker = RtspWorker(st, db_camera_id)
        worker.start()
    # webcam_push cameras don't need a thread — browser sends frames via HTTP

    return {"ok": True, "cam_id": cam_id}


def stop_camera(cam_id: str) -> dict:
    with _cameras_lock:
        st = _cameras.get(cam_id)
        if not st:
            return {"ok": False, "error": "Camera not found"}
        st.running = False
        st.connected = False
    return {"ok": True}


def push_webcam_frame(cam_id: str, jpeg_bytes: bytes, db_camera_id: int) -> list[dict]:
    """
    Called by the POST /api/live/{cam_id}/frame endpoint.
    Decodes the JPEG, runs detection, stores the snapshot.
    Returns a list of detection event dicts.
    """
    with _cameras_lock:
        st = _cameras.get(cam_id)

    if st is None or not st.running:
        return []

    arr = np.frombuffer(jpeg_bytes, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return []

    st.frame_count += 1
    st.last_frame_ts = time.monotonic()

    # Store snapshot
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
    if ok:
        with st.latest_jpeg_lock:
            st.latest_jpeg = bytes(buf)

    now = time.monotonic()
    ts = now  # absolute time used as timestamp

    events = _process_frame(
        cam_id, st.name, db_camera_id,
        frame, st.frame_count, ts,
    )
    for ev in events:
        _broadcast(cam_id, ev)

    return events


def get_snapshot(cam_id: str) -> Optional[bytes]:
    with _cameras_lock:
        st = _cameras.get(cam_id)
    if st is None:
        return None
    with st.latest_jpeg_lock:
        return st.latest_jpeg


def test_stream_url(url: str, timeout: float = 5.0) -> dict:
    """
    Try to open an RTSP/MJPEG URL and read one frame.
    Returns {"ok": bool, "error": str|None, "resolution": [w, h]|None}
    """
    cap = cv2.VideoCapture(url)
    cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, int(timeout * 1000))
    cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, int(timeout * 1000))

    if not cap.isOpened():
        cap.release()
        return {"ok": False, "error": "Cannot open URL", "resolution": None}

    ok, frame = cap.read()
    cap.release()

    if not ok or frame is None:
        return {"ok": False, "error": "Stream opened but no frame received", "resolution": None}

    h, w = frame.shape[:2]
    return {"ok": True, "error": None, "resolution": [w, h]}
