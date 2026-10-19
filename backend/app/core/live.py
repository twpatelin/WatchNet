"""
WatchNet — Live Camera Monitoring Manager (v3 — Threat Engine Integrated).

Key capabilities:
  1. Multi-camera execution:
     - Android phones: RTSP / MJPEG worker thread via OpenCV VideoCapture.
     - Laptop webcam: browser captures via getUserMedia, POSTs JPEG frames.
  2. Threat & Event Detection:
     - Leverages threat_engine to distinguish normal objects from actual threats.
     - Weapons (knife, bat, scissors) -> critical/high alerts.
     - Flame / Fire anomaly -> critical environmental alert.
     - Perimeter security zone intrusion -> high behavioral alert.
     - Prolonged loitering (>8s) -> medium behavioral alert.
     - Crowd gathering (>=3) -> medium congestion alert.
  3. Cooldown deduplication:
     - Prevents flooding incidents DB when same event continues across frames.
  4. Real-time broadcast:
     - WebSocket pushes events, heartbeats, and status to frontend.
     - Serves annotated JPEG snapshots and continuous MJPEG streams.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from .detector import detect_frame, save_evidence_frame, save_thumbnail, Detection
from .threat_engine import analyze_frame_threats, draw_security_hud, ThreatEvent
from ..config import get_settings
from ..database import get_conn

log = logging.getLogger("watchnet.live")


# ─── Standby Placeholder Frame ───────────────────────────────────────────────

_STANDBY_JPEG: Optional[bytes] = None


def get_standby_jpeg(label: str = "Awaiting Video Stream") -> bytes:
    """Return a clean 640x480 dark surveillance standby image."""
    global _STANDBY_JPEG
    if _STANDBY_JPEG is None:
        img = np.full((480, 640, 3), 24, dtype=np.uint8)
        # Subtle grid background
        for y in range(0, 480, 40):
            cv2.line(img, (0, y), (640, y), (35, 35, 35), 1)
        for x in range(0, 640, 40):
            cv2.line(img, (x, 0), (x, 480), (35, 35, 35), 1)

        cv2.rectangle(img, (20, 20), (620, 460), (55, 55, 55), 1)
        cv2.putText(img, "WATCHNET SURVEILLANCE", (190, 210),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.70, (140, 140, 140), 2, cv2.LINE_AA)
        cv2.putText(img, "[ CAMERA STANDBY / OFFLINE ]", (170, 250),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 1, cv2.LINE_AA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        _STANDBY_JPEG = bytes(buf) if ok else b""
    return _STANDBY_JPEG


# ─── Camera State Dataclass ──────────────────────────────────────────────────

@dataclass
class CameraStatus:
    cam_id: str
    name: str
    source_type: str          # "rtsp" | "webcam_push"
    source_url: str
    running: bool = False
    connected: bool = False
    error: Optional[str] = None
    fps_actual: float = 0.0
    frame_count: int = 0
    last_frame_ts: float = 0.0
    # Latest annotated JPEG for snapshot & streaming
    latest_jpeg: Optional[bytes] = None
    latest_jpeg_lock: threading.Lock = field(default_factory=threading.Lock)
    # Incident cooldown tracker: threat_type -> last_alert_time
    last_incident_ts: dict = field(default_factory=dict)
    # Multi-frame tracker state for loitering & behavioral analysis
    tracker_state: dict = field(default_factory=dict)
    # Custom interactive restricted zone polygon (normalized coords [[x, y], ...])
    restricted_polygon: Optional[list[tuple[float, float]]] = None
    # Latest cached threat events & detections
    cached_threats: list[ThreatEvent] = field(default_factory=list)
    cached_detections: list[Detection] = field(default_factory=list)


_cameras: dict[str, CameraStatus] = {}
_cameras_lock = threading.Lock()

_ws_subscribers: dict[str, list[queue.Queue]] = {}
_ws_lock = threading.Lock()


# ─── WebSocket Event Dispatch ─────────────────────────────────────────────────

def _broadcast(cam_id: str, msg: dict) -> None:
    with _ws_lock:
        subs = list(_ws_subscribers.get(cam_id, []))
    dead = []
    for q in subs:
        try:
            q.put_nowait(msg)
        except queue.Full:
            dead.append(q)
    if dead:
        with _ws_lock:
            for q in dead:
                try:
                    _ws_subscribers[cam_id].remove(q)
                except ValueError:
                    pass


def subscribe(cam_id: str) -> queue.Queue:
    q: queue.Queue = queue.Queue(maxsize=60)
    with _ws_lock:
        _ws_subscribers.setdefault(cam_id, []).append(q)
    return q


def unsubscribe(cam_id: str, q: queue.Queue) -> None:
    with _ws_lock:
        subs = _ws_subscribers.get(cam_id, [])
        if q in subs:
            subs.remove(q)


# ─── Threat Processing & Database Storage ─────────────────────────────────────

def _process_frame_ai(
    status: CameraStatus,
    db_camera_id: int,
    frame_bgr: np.ndarray,
    frame_idx: int,
    ts_sec: float,
) -> tuple[list[dict], bytes]:
    """
    Executes YOLOv8 object detection + WatchNet Threat Engine.
    Saves verified threat incidents to SQLite with evidence images.
    Returns:
      (event_dicts_for_broadcast, annotated_jpeg_bytes)
    """
    s = get_settings()
    now = time.monotonic()

    # 1. Run raw YOLO detection
    raw_detections = detect_frame(frame_bgr, conf=s.yolo_conf)

    # 2. Run WatchNet Threat Engine
    threat_events, normal_objects = analyze_frame_threats(
        frame_bgr, raw_detections, ts_sec, status.tracker_state,
        source_tag=status.name, frame_idx=frame_idx
    )

    if threat_events:
        log.info(
            "[%s Frame #%d] Threat Engine detected %d event(s): %s",
            status.cam_id, frame_idx, len(threat_events),
            [f"{e.threat_type}:{e.label} ({e.confidence:.1%})" for e in threat_events]
        )

    status.cached_threats = threat_events
    status.cached_detections = normal_objects

    # 3. Render Annotated Security HUD Frame
    annotated_frame = draw_security_hud(
        frame_bgr, normal_objects, threat_events,
        draw_zone=s.restricted_zone_enabled, tracker_state=status.tracker_state
    )
    ok, buf = cv2.imencode(".jpg", annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
    annotated_jpeg = bytes(buf) if ok else get_standby_jpeg()

    # 4. Handle Incident Recording & Evidence Generation
    new_events = []
    for ev in threat_events:
        # Check if threat type is configured for incident creation
        if ev.threat_type not in s.alert_threat_types:
            continue

        # Cooldown check: avoid duplicate alerts for continuous event
        last_alert = status.last_incident_ts.get(ev.threat_type, 0.0)
        if now - last_alert < s.incident_cooldown_sec:
            log.info(
                "[DIAGNOSTIC] [%s #%d] Model: %s | Class: %s | Conf: %.1f%% | BBox: %s | Decision: REJECTED (Reason: incident cooldown active, %.1fs < %.1fs) | Saved to DB: NO",
                status.name, frame_idx, ev.extra.get("model", ev.threat_type), ev.threat_type, ev.confidence * 100, ev.bbox, now - last_alert, s.incident_cooldown_sec
            )
            continue
        status.last_incident_ts[ev.threat_type] = now

        # Generate Evidence & Thumbnail file paths
        ts_str = f"{int(ts_sec // 60):02d}m{int(ts_sec % 60):02d}s"
        base_name = f"cam{status.cam_id}_f{frame_idx}_{ev.threat_type}_{ts_str}"
        ev_rel = f"evidence/{base_name}.jpg"
        th_rel = f"thumbnails/{base_name}_thumb.jpg"

        evidence_abs = s.data_dir / ev_rel
        thumb_abs = s.data_dir / th_rel

        # Save annotated evidence image
        evidence_abs.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(evidence_abs), annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
        save_thumbnail(frame_bgr, thumb_abs)

        x1, y1, x2, y2 = ev.bbox

        # Store incident in SQLite DB
        with get_conn() as conn:
            conn.execute(
                """INSERT INTO incidents
                   (camera_name, threat_type, severity, confidence,
                    frame_number, timestamp_sec, evidence_path, thumbnail_path,
                    bbox_x1, bbox_y1, bbox_x2, bbox_y2, notes, source)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,'live')""",
                (
                    status.name, ev.threat_type, ev.severity,
                    round(ev.confidence, 4), frame_idx, round(ts_sec, 2),
                    ev_rel, th_rel,
                    round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1),
                    ev.details,
                ),
            )
            incident_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]

        log.info(
            "[DIAGNOSTIC] [%s #%d] Model: %s | Class: %s | Conf: %.1f%% | BBox: %s | Decision: ACCEPTED | Saved to DB: YES (Incident #%d, Evidence: %s)",
            status.name, frame_idx, ev.extra.get("model", ev.threat_type), ev.threat_type, ev.confidence * 100, ev.bbox, incident_id, ev_rel
        )

        event_payload = {
            "type": "detection",
            "cam_id": status.cam_id,
            "threat_type": ev.threat_type,
            "label": ev.label,
            "severity": ev.severity,
            "confidence": round(ev.confidence, 3),
            "bbox": [round(x1), round(y1), round(x2), round(y2)],
            "ts": round(ts_sec, 2),
            "evidence_path": ev_rel,
            "incident_id": incident_id,
            "details": ev.details,
        }
        new_events.append(event_payload)
        log.warning(
            "ALERT [%s] %s (sev=%s conf=%.0f%%) id=%d",
            status.name, ev.label, ev.severity, ev.confidence * 100, incident_id
        )

    return new_events, annotated_jpeg


# ─── Stream URL Normalization Helper ─────────────────────────────────────────

def normalize_stream_url(url: str) -> list[str]:
    """
    Returns candidate stream URLs.
    If user enters 'http://192.168.43.123:8080', candidates include:
    ['http://192.168.43.123:8080/video', 'http://192.168.43.123:8080/videofeed', ...]
    """
    url = url.strip()
    if not url:
        return []

    # Handle https typos for local IP Webcam
    if url.startswith("https://"):
        url = "http://" + url[8:]

    candidates = [url]
    # Check if missing endpoint path
    parsed_parts = url.split("://", 1)
    if len(parsed_parts) == 2:
        host_port = parsed_parts[1].split("/", 1)
        if len(host_port) == 1 or not host_port[1].strip():
            base = url.rstrip("/")
            candidates = [
                f"{base}/video",
                f"{base}/videofeed",
                f"{base}/shot.jpg",
                base,
            ]
    return candidates


# ─── RTSP / IP Webcam Worker Thread ──────────────────────────────────────────

class RtspWorker(threading.Thread):
    """
    Connects to Android IP Webcam / RTSP stream via OpenCV.
    Samples frames, runs Threat Engine, generates annotated snapshots,
    and updates heartbeat and status.
    """
    DETECT_INTERVAL_SEC = 1.5       # AI detection cadence
    HEARTBEAT_INTERVAL_SEC = 2.5    # UI status heartbeat
    RECONNECT_DELAY_SEC = 4.0

    def __init__(self, status: CameraStatus, db_camera_id: int):
        super().__init__(daemon=True, name=f"rtsp-{status.cam_id}")
        self.status = status
        self.db_camera_id = db_camera_id

    def run(self) -> None:
        s = self.status
        log.info("[%s] Worker starting for %s", s.cam_id, s.source_url)
        start_ts = time.monotonic()
        frame_idx = 0

        # Determine effective stream URL
        candidates = normalize_stream_url(s.source_url)
        effective_url = candidates[0] if candidates else s.source_url

        while s.running:
            cap = None
            opened = False

            # Try candidate stream endpoints
            for cand in candidates:
                if not s.running:
                    break
                test_cap = cv2.VideoCapture(cand)
                test_cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000)
                test_cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 4000)
                if test_cap.isOpened():
                    ok, _ = test_cap.read()
                    if ok:
                        cap = test_cap
                        effective_url = cand
                        opened = True
                        break
                    test_cap.release()

            if not opened or cap is None:
                s.connected = False
                s.error = "Cannot connect to camera stream. Verify IP address, port, and that IP Webcam is active."
                _broadcast(s.cam_id, {
                    "type": "status",
                    "cam_id": s.cam_id,
                    "connected": False,
                    "error": s.error,
                })
                time.sleep(self.RECONNECT_DELAY_SEC)
                continue

            s.connected = True
            s.error = None
            _broadcast(s.cam_id, {
                "type": "status",
                "cam_id": s.cam_id,
                "connected": True,
                "error": None,
                "active_url": effective_url,
            })
            log.info("[%s] Connected to stream: %s", s.cam_id, effective_url)

            last_detect = 0.0
            last_heartbeat = 0.0
            fps_count = 0
            fps_start = time.monotonic()

            try:
                while s.running:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        log.warning("[%s] Stream frame read failed", s.cam_id)
                        break

                    now = time.monotonic()
                    ts_sec = now - start_ts
                    frame_idx += 1
                    fps_count += 1
                    s.frame_count = frame_idx
                    s.last_frame_ts = now

                    # ── Run AI Threat Detection at controlled interval ──
                    if now - last_detect >= self.DETECT_INTERVAL_SEC:
                        last_detect = now
                        try:
                            events, ann_jpeg = _process_frame_ai(
                                s, self.db_camera_id, frame, frame_idx, ts_sec
                            )
                            with s.latest_jpeg_lock:
                                s.latest_jpeg = ann_jpeg

                            for ev in events:
                                _broadcast(s.cam_id, ev)
                        except Exception as exc:
                            log.error("[%s] AI detection error: %s", s.cam_id, exc)
                    else:
                        # Quick annotation for smooth live preview
                        if s.cached_threats or s.cached_detections:
                            annotated = draw_security_hud(
                                frame, s.cached_detections, s.cached_threats,
                                draw_zone=get_settings().restricted_zone_enabled,
                                tracker_state=s.tracker_state
                            )
                            ok_e, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 72])
                            if ok_e:
                                with s.latest_jpeg_lock:
                                    s.latest_jpeg = bytes(buf)
                        else:
                            ok_e, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                            if ok_e:
                                with s.latest_jpeg_lock:
                                    s.latest_jpeg = bytes(buf)

                    # ── Periodic Heartbeat ──
                    if now - last_heartbeat >= self.HEARTBEAT_INTERVAL_SEC:
                        elapsed = now - fps_start
                        if elapsed > 0:
                            s.fps_actual = round(fps_count / elapsed, 1)
                        last_heartbeat = now
                        _broadcast(s.cam_id, {
                            "type": "heartbeat",
                            "cam_id": s.cam_id,
                            "frame": frame_idx,
                            "fps": s.fps_actual,
                            "ts": round(ts_sec, 1),
                        })

            finally:
                if cap is not None:
                    cap.release()
                if s.running:
                    s.connected = False
                    s.error = "Camera stream disconnected. Reconnecting..."
                    _broadcast(s.cam_id, {
                        "type": "status",
                        "cam_id": s.cam_id,
                        "connected": False,
                        "error": s.error,
                    })
                    time.sleep(self.RECONNECT_DELAY_SEC)

        s.running = False
        s.connected = False
        _broadcast(s.cam_id, {
            "type": "status",
            "cam_id": s.cam_id,
            "connected": False,
            "error": None,
        })
        log.info("[%s] Worker stopped", s.cam_id)


# ─── Public Camera Management API ────────────────────────────────────────────

def get_all_cameras() -> list[dict]:
    with _cameras_lock:
        return [
            {
                "cam_id": st.cam_id,
                "name": st.name,
                "source_type": st.source_type,
                "source_url": st.source_url,
                "running": st.running,
                "connected": st.connected,
                "error": st.error,
                "fps": st.fps_actual,
                "frame_count": st.frame_count,
            }
            for st in _cameras.values()
        ]


def start_camera(
    cam_id: str,
    name: str,
    source_type: str,
    source_url: str,
    db_camera_id: int,
    restricted_polygon: Optional[list] = None,
) -> dict:
    with _cameras_lock:
        existing = _cameras.get(cam_id)
        if existing and existing.running:
            return {"ok": False, "error": "Camera already running"}

        norm_poly = None
        if restricted_polygon and len(restricted_polygon) >= 3:
            norm_poly = [(float(p[0]), float(p[1])) for p in restricted_polygon]

        init_tracker = {}
        if norm_poly:
            init_tracker["custom_polygon"] = norm_poly

        st = CameraStatus(
            cam_id=cam_id,
            name=name,
            source_type=source_type,
            source_url=source_url,
            running=True,
            connected=True if source_type == "webcam_push" else False,
            restricted_polygon=norm_poly,
            tracker_state=init_tracker,
        )
        _cameras[cam_id] = st

    if source_type == "rtsp":
        worker = RtspWorker(st, db_camera_id)
        worker.start()

    return {"ok": True, "cam_id": cam_id}


def set_camera_zone(cam_id: str, polygon: Optional[list] = None) -> None:
    """Update custom interactive restricted zone for a camera live."""
    with _cameras_lock:
        st = _cameras.get(cam_id)
        if st is not None:
            if polygon and len(polygon) >= 3:
                norm_poly = [(float(p[0]), float(p[1])) for p in polygon]
                st.restricted_polygon = norm_poly
                st.tracker_state["custom_polygon"] = norm_poly
            else:
                st.restricted_polygon = None
                st.tracker_state["custom_polygon"] = []
            # Reset zone alert state on tracks so new area takes effect immediately
            for trk in st.tracker_state.get("tracks", []):
                trk["alerted_zone"] = False


def stop_camera(cam_id: str) -> dict:
    with _cameras_lock:
        st = _cameras.get(cam_id)
        if not st:
            return {"ok": False, "error": "Camera not found"}
        st.running = False
        st.connected = False
    _broadcast(cam_id, {
        "type": "status",
        "cam_id": cam_id,
        "connected": False,
        "error": None,
    })
    return {"ok": True}


def push_webcam_frame(cam_id: str, jpeg_bytes: bytes, db_camera_id: int) -> list[dict]:
    """
    Called by POST /api/live/cameras/{cam_name}/frame from the laptop browser webcam.
    Decodes the frame, executes the Threat Engine, stores evidence, and broadcasts events.
    """
    with _cameras_lock:
        st = _cameras.get(cam_id)
        if st is None or not st.running:
            with get_conn() as conn:
                row = conn.execute("SELECT * FROM cameras WHERE id=?", (db_camera_id,)).fetchone()
            if row:
                import json
                zone_raw = row["restricted_zone"] if "restricted_zone" in row.keys() else ""
                poly = None
                if zone_raw and zone_raw.strip():
                    try:
                        poly = json.loads(zone_raw)
                    except Exception:
                        poly = None
                norm_poly = [(float(p[0]), float(p[1])) for p in poly] if poly and len(poly) >= 3 else None
                init_tracker = {"custom_polygon": norm_poly} if norm_poly else {}
                st = CameraStatus(
                    cam_id=cam_id,
                    name=row["name"],
                    source_type=row["source_type"],
                    source_url=row["source_url"] or "",
                    running=True,
                    connected=True,
                    restricted_polygon=norm_poly,
                    tracker_state=init_tracker,
                )
                _cameras[cam_id] = st

    if st is None or not st.running:
        log.warning("[%s] Frame pushed but camera not running (status=%s)", cam_id, "None" if st is None else "stopped")
        return []

    arr = np.frombuffer(jpeg_bytes, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        log.warning("[%s] Failed to decode pushed JPEG frame", cam_id)
        return []

    now = time.monotonic()
    st.frame_count += 1
    st.last_frame_ts = now
    st.connected = True
    st.error = None

    try:
        events, ann_jpeg = _process_frame_ai(
            st, db_camera_id, frame, st.frame_count, now
        )
        if events:
            log.info("[%s] push_webcam_frame created %d incident(s): %s", cam_id, len(events), [e.get("label") for e in events])
        with st.latest_jpeg_lock:
            st.latest_jpeg = ann_jpeg

        for ev in events:
            _broadcast(cam_id, ev)

        _broadcast(cam_id, {
            "type": "heartbeat",
            "cam_id": cam_id,
            "frame": st.frame_count,
            "fps": 0,
            "ts": round(now, 1),
        })
        return events
    except Exception as exc:
        log.error("[%s] Webcam detection error: %s", cam_id, exc)
        return []


def get_snapshot(cam_id: str) -> bytes:
    """Return latest annotated JPEG frame or clean standby image."""
    with _cameras_lock:
        st = _cameras.get(cam_id)
    if st is None or not st.running:
        return get_standby_jpeg()
    with st.latest_jpeg_lock:
        return st.latest_jpeg if st.latest_jpeg is not None else get_standby_jpeg()


def test_stream_url(url: str, timeout: float = 6.0) -> dict:
    """
    Tests connectivity to an IP camera stream URL.
    Tries primary URL and normalized variants (/video, /videofeed).
    """
    candidates = normalize_stream_url(url)
    if not candidates:
        return {"ok": False, "error": "No stream URL specified", "resolution": None}

    last_error = "Cannot open stream"
    for cand in candidates:
        try:
            cap = cv2.VideoCapture(cand)
            cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, int(timeout * 1000))
            cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, int(timeout * 1000))

            if cap.isOpened():
                ok, frame = cap.read()
                cap.release()
                if ok and frame is not None:
                    h, w = frame.shape[:2]
                    return {
                        "ok": True,
                        "error": None,
                        "resolution": [w, h],
                        "active_url": cand,
                    }
                else:
                    last_error = f"Connected to {cand} but no video frame received"
            else:
                cap.release()
                last_error = f"Cannot open URL: {cand}"
        except Exception as e:
            last_error = str(e)

    return {
        "ok": False,
        "error": f"{last_error}. Ensure phone is on the same hotspot/Wi-Fi and IP Webcam is running.",
        "resolution": None,
    }
