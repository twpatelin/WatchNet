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
import re
import threading
import time
import urllib.parse
import urllib.request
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
    # Diagnostic health metrics
    inference_running: bool = False
    inference_error: Optional[str] = None
    last_inference_ts: float = 0.0
    total_detections_count: int = 0
    last_incident: Optional[dict] = None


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

    # 2. Run WatchNet Threat Engine with camera-specific roles:
    #    Camera 1: Person presence only
    #    Cameras 2-4 (and 5): Zone Intrusion, Fall Detection, Fire Detection
    is_cam1 = (status.cam_id == "CAM01" or "CAM-01" in status.name or "CAM01" in status.name)
    threat_events, normal_objects = analyze_frame_threats(
        frame_bgr, raw_detections, ts_sec, status.tracker_state,
        source_tag=status.name, frame_idx=frame_idx,
        camera_id=status.cam_id,
        camera_role="person_only" if is_cam1 else "threats",
    )

    if threat_events:
        log.info(
            "[%s Frame #%d] Threat Engine detected %d event(s): %s",
            status.cam_id, frame_idx, len(threat_events),
            [f"{e.threat_type}:{e.label} ({e.confidence:.1%})" for e in threat_events]
        )

    status.cached_threats = threat_events
    status.cached_detections = normal_objects

    # 3. Render Annotated Security HUD Frame (only draw zone if camera has an explicitly configured polygon)
    has_zone = bool(status.restricted_polygon and len(status.restricted_polygon) >= 3)
    annotated_frame = draw_security_hud(
        frame_bgr, normal_objects, threat_events,
        draw_zone=s.restricted_zone_enabled and not is_cam1 and has_zone,
        tracker_state=status.tracker_state,
        is_cam1=is_cam1
    )
    ok, buf = cv2.imencode(".jpg", annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
    annotated_jpeg = bytes(buf) if ok else get_standby_jpeg()

    # 4. Handle Incident Recording & Evidence Generation
    new_events = []
    for ev in threat_events:
        # Check if threat type is configured for incident creation
        if ev.threat_type not in s.alert_threat_types:
            continue

        # Cooldown check: avoid duplicate alerts for continuous event.
        # For zone_intrusion and person_detected, track cooldown per track_id so new/different intruders are never blocked!
        cooldown_key = f"zone_{ev.extra.get('track_id')}" if (ev.threat_type == "zone_intrusion" and ev.extra.get("track_id")) else ev.threat_type
        if ev.threat_type == "person_detected" and ev.extra.get("track_id"):
            cooldown_key = f"person_{ev.extra.get('track_id')}"

        last_alert = status.last_incident_ts.get(cooldown_key, 0.0)
        cooldown_sec = 3.5 if ("zone_" in cooldown_key or "person_" in cooldown_key) else s.incident_cooldown_sec
        if now - last_alert < cooldown_sec:
            log.info(
                "[DIAGNOSTIC] [%s #%d] Model: %s | Class: %s | Conf: %.1f%% | BBox: %s | Decision: REJECTED (Reason: incident cooldown active, %.1fs < %.1fs) | Saved to DB: NO",
                status.name, frame_idx, ev.extra.get("model", ev.threat_type), ev.threat_type, ev.confidence * 100, ev.bbox, now - last_alert, cooldown_sec
            )
            continue
        status.last_incident_ts[cooldown_key] = now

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

        # Verify evidence image exists on disk before inserting DB record
        if not evidence_abs.exists() or evidence_abs.stat().st_size == 0:
            log.error("[%s] Evidence image write verification failed: %s", status.name, evidence_abs)
            continue

        x1, y1, x2, y2 = ev.bbox

        # Store incident in SQLite DB
        with get_conn() as conn:
            conn.execute(
                """INSERT INTO incidents
                   (camera_name, threat_type, severity, confidence,
                    frame_number, timestamp_sec, evidence_path, thumbnail_path,
                    bbox_x1, bbox_y1, bbox_x2, bbox_y2, notes, source, is_operational, provenance)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,'live', 1, 'operational')""",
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

    # Update diagnostic health telemetry
    status.inference_running = True
    status.inference_error = None
    status.last_inference_ts = time.time()
    if new_events:
        status.total_detections_count += len(new_events)
        status.last_incident = new_events[-1]

    return new_events, annotated_jpeg


# ─── Stream URL Normalization & WebCap Scraper Helper ───────────────────────

def _extract_stream_urls_from_html(html_text: str, base_url: str) -> list[str]:
    """
    Scrapes embedded video stream endpoints from WebCap / IP Webcam web dashboard.
    Extracts <img>, <video>, <source>, <script> stream URLs.
    """
    found: list[str] = []
    # 1. HTML video/image tags
    tag_matches = re.findall(
        r'<(?:img|video|source|iframe)[^>]+(?:src|data-src)=["\']([^"\']+)["\']',
        html_text, re.IGNORECASE
    )
    for src in tag_matches:
        src_lower = src.lower()
        if any(kw in src_lower for kw in ["video", "feed", "mjpeg", "mjpg", "stream", "live", "shot", "capture"]):
            full = urllib.parse.urljoin(base_url, src)
            if full not in found:
                found.append(full)

    # 2. JavaScript / JSON variable assignments
    js_matches = re.findall(
        r'["\'](/[^"\']*(?:video|videofeed|mjpeg|mjpg|stream|shot\.jpg)[^"\']*)["\']',
        html_text, re.IGNORECASE
    )
    for path in js_matches:
        full = urllib.parse.urljoin(base_url, path)
        if full not in found:
            found.append(full)

    # 3. RTSP URLs inside HTML or scripts
    rtsp_matches = re.findall(r'(rtsp://[^\s"\'<>]+)', html_text, re.IGNORECASE)
    for r_url in rtsp_matches:
        if r_url not in found:
            found.append(r_url)

    return found


def normalize_stream_url(url: str) -> list[str]:
    """
    Resolves any camera URL (WebCap dashboard, IP Webcam, MJPEG, or RTSP) into candidate direct video streams.
    Handles bare IPs, web dashboard pages, and standard CCTV stream routes.
    """
    url = url.strip()
    if not url:
        return []

    # If scheme missing, default to http://
    if not url.startswith("http://") and not url.startswith("https://") and not url.startswith("rtsp://") and not url.startswith("rtmp://"):
        url = "http://" + url

    # Handle https typos for local LAN phone cameras
    if url.startswith("https://"):
        url = "http://" + url[8:]

    candidates: list[str] = []

    # If RTSP stream, try as-is and common RTSP paths
    if url.startswith("rtsp://"):
        candidates.append(url)
        parsed = urllib.parse.urlparse(url)
        base = f"rtsp://{parsed.netloc}"
        for ep in ["/h264_pcm.sdp", "/live", "/ch0", "/onvif1"]:
            cand = f"{base}{ep}"
            if cand not in candidates:
                candidates.append(cand)
        return candidates

    parsed = urllib.parse.urlparse(url)
    base = f"{parsed.scheme}://{parsed.netloc}"
    path = parsed.path.lower()

    # If already pointing to an obvious direct video stream endpoint, return it immediately without HTTP probe
    is_direct_endpoint = any(path.endswith(ext) or ext in path for ext in [".mjpg", ".mjpeg", ".mp4", "/video", "/videofeed", "/stream", "/shot.jpg", "action=stream"])
    if is_direct_endpoint:
        return [url]

    # Probe the URL via fast HTTP GET (timeout 2.5s) to check if it returns HTML dashboard
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "WatchNet-SmartHome/2.0"}
        )
        with urllib.request.urlopen(req, timeout=2.5) as resp:
            content_type = resp.headers.get("Content-Type", "").lower()
            if "multipart/x-mixed-replace" in content_type or "video/" in content_type:
                # Direct stream confirmed!
                if url not in candidates:
                    candidates.insert(0, url)
                return candidates
            elif "text/html" in content_type:
                # HTML Dashboard returned (e.g. WebCap web interface)
                html_bytes = resp.read(65536)
                html_text = html_bytes.decode("utf-8", errors="ignore")
                extracted = _extract_stream_urls_from_html(html_text, url)
                for ext_u in extracted:
                    if ext_u not in candidates:
                        candidates.append(ext_u)
    except Exception as exc:
        log.debug("HTTP stream probe on %s failed: %s", url, exc)

    # Standard WebCap / Android IP Webcam endpoint matrix
    standard_endpoints = [
        f"{base}/video",
        f"{base}/videofeed",
        f"{base}/mjpeg",
        f"{base}/stream",
        f"{base}/live",
        f"{base}/mjpg/video.mjpg",
        f"{base}/video.cgi",
        f"{base}/?action=stream",
        f"{base}/shot.jpg",
    ]
    for ep in standard_endpoints:
        if ep not in candidates:
            candidates.append(ep)

    # RTSP fallbacks if phone supports RTSP on same host
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8080
    candidates.append(f"rtsp://{host}:{port}/h264_pcm.sdp")
    candidates.append(f"rtsp://{host}:8554/live")

    if url not in candidates:
        candidates.append(url)

    return candidates


# ─── RTSP / WebCap / IP Webcam Worker Thread ────────────────────────────────

class RtspWorker(threading.Thread):
    """
    Connects to Android WebCap / IP Webcam / RTSP stream via OpenCV.
    Decoupled Architecture:
      1. Background capture thread drains stream frames at full rate (zero network buffer lag).
      2. AI worker thread runs Threat Engine at controlled cadence (0.35s ~ 3 FPS) without stalling video.
      3. Automatically reconnects on network drop or phone sleep.
    """
    DETECT_INTERVAL_SEC = 0.35      # ~3 FPS AI detection cadence per camera (ideal for i5 CPU)
    HEARTBEAT_INTERVAL_SEC = 2.0    # UI status heartbeat
    RECONNECT_DELAY_SEC = 3.0       # Reconnect delay

    def __init__(self, status: CameraStatus, db_camera_id: int):
        super().__init__(daemon=True, name=f"worker-{status.cam_id}")
        self.status = status
        self.db_camera_id = db_camera_id
        self._raw_frame: Optional[np.ndarray] = None
        self._raw_frame_lock = threading.Lock()
        self._capture_active = False

    def _capture_loop(self, cap: cv2.VideoCapture) -> None:
        """Dedicated high-speed frame ingestion loop to prevent buffer lag."""
        s = self.status
        consecutive_failures = 0
        while s.running and self._capture_active:
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                consecutive_failures += 1
                if consecutive_failures >= 25:
                    log.warning("[%s] Frame read failed %d times consecutively, stream ended", s.cam_id, consecutive_failures)
                    break
                time.sleep(0.04)
                continue
            consecutive_failures = 0
            with self._raw_frame_lock:
                self._raw_frame = frame
            s.frame_count += 1
            s.last_frame_ts = time.monotonic()
            time.sleep(0.01)  # small pause to allow other threads to execute
        self._capture_active = False

    def run(self) -> None:
        s = self.status
        log.info("[%s] Smart Home CCTV Worker starting for %s", s.cam_id, s.source_url)
        start_ts = time.monotonic()
        frame_idx = 0

        while s.running:
            if not s.source_url or not s.source_url.strip():
                s.connected = False
                s.error = "No stream URL configured. Click the gear icon to set phone IP/URL."
                _broadcast(s.cam_id, {
                    "type": "status",
                    "cam_id": s.cam_id,
                    "connected": False,
                    "error": s.error,
                })
                time.sleep(self.RECONNECT_DELAY_SEC)
                continue

            # Resolve candidate stream URLs
            candidates = normalize_stream_url(s.source_url)
            effective_url = candidates[0] if candidates else s.source_url

            # Fast TCP socket pre-check on primary host to avoid 30s OpenCV Windows hang
            parsed = urllib.parse.urlparse(effective_url)
            if parsed.hostname and parsed.scheme in ("http", "https", "rtsp"):
                default_port = 554 if parsed.scheme == "rtsp" else 8080
                port = parsed.port or default_port
                import socket
                try:
                    with socket.create_connection((parsed.hostname, port), timeout=1.2):
                        pass
                except Exception as conn_err:
                    s.connected = False
                    s.error = f"Cannot reach {parsed.hostname}:{port}. Ensure phone is on hotspot and WebCap is running."
                    _broadcast(s.cam_id, {
                        "type": "status",
                        "cam_id": s.cam_id,
                        "connected": False,
                        "error": s.error,
                    })
                    time.sleep(self.RECONNECT_DELAY_SEC)
                    continue

            cap = None
            opened = False

            # Try candidate stream endpoints (limit to top 3 to prevent long delays)
            for cand in candidates[:3]:
                if not s.running:
                    break
                test_cap = cv2.VideoCapture(cand)
                test_cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 3000)
                test_cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 2500)
                test_cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

                if test_cap.isOpened():
                    ok, initial_frame = test_cap.read()
                    if ok and initial_frame is not None and initial_frame.size > 0:
                        cap = test_cap
                        effective_url = cand
                        opened = True
                        with self._raw_frame_lock:
                            self._raw_frame = initial_frame
                        break
                    test_cap.release()

            if not opened or cap is None:
                s.connected = False
                s.error = "Cannot connect to camera stream. Ensure phone is on the same hotspot/Wi-Fi and WebCap server is started."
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
            log.info("[%s] Successfully connected to live stream: %s", s.cam_id, effective_url)

            # Start high-speed stream capture thread
            self._capture_active = True
            capture_thread = threading.Thread(
                target=self._capture_loop,
                args=(cap,),
                daemon=True,
                name=f"cap-{s.cam_id}"
            )
            capture_thread.start()

            last_detect = 0.0
            last_heartbeat = 0.0
            fps_count = 0
            fps_start = time.monotonic()

            try:
                while s.running and self._capture_active:
                    # Get latest frame from capture thread
                    with self._raw_frame_lock:
                        frame = self._raw_frame.copy() if self._raw_frame is not None else None

                    if frame is None:
                        time.sleep(0.04)
                        continue

                    now = time.monotonic()
                    ts_sec = now - start_ts
                    frame_idx += 1
                    fps_count += 1
                    s.frame_count = frame_idx
                    s.last_frame_ts = now

                    # Run AI Threat Detection at controlled interval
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
                        # Quick HUD overlay using cached detections for smooth display
                        is_cam1_worker = (s.cam_id == "CAM01" or "CAM-01" in s.name or "CAM01" in s.name)
                        has_zone_worker = bool(s.restricted_polygon and len(s.restricted_polygon) >= 3)
                        if s.cached_threats or s.cached_detections:
                            annotated = draw_security_hud(
                                frame, s.cached_detections, s.cached_threats,
                                draw_zone=get_settings().restricted_zone_enabled and not is_cam1_worker and has_zone_worker,
                                tracker_state=s.tracker_state,
                                is_cam1=is_cam1_worker,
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

                    # Periodic Heartbeat
                    if now - last_heartbeat >= self.HEARTBEAT_INTERVAL_SEC:
                        elapsed = now - fps_start
                        if elapsed > 0:
                            s.fps_actual = round(fps_count / elapsed, 1)
                        last_heartbeat = now
                        fps_count = 0
                        fps_start = now
                        _broadcast(s.cam_id, {
                            "type": "heartbeat",
                            "cam_id": s.cam_id,
                            "frame": frame_idx,
                            "fps": s.fps_actual,
                            "ts": round(ts_sec, 1),
                        })

                    time.sleep(0.03)  # ~30 FPS loop for UI updates

            finally:
                self._capture_active = False
                if capture_thread.is_alive():
                    capture_thread.join(timeout=1.5)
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
                "inference_status": "running" if st.inference_running else ("error" if st.inference_error else ("running" if st.running else "idle")),
                "inference_error": st.inference_error,
                "last_inference_ts": st.last_inference_ts,
                "total_detections_count": st.total_detections_count,
                "last_incident": st.last_incident,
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
            existing.running = False
            time.sleep(0.08)

        norm_poly = None
        if restricted_polygon and len(restricted_polygon) >= 3:
            norm_poly = [(float(p[0]), float(p[1])) for p in restricted_polygon]

        init_tracker = {"custom_polygon": norm_poly}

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
                st.tracker_state["custom_polygon"] = None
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
                init_tracker = {"custom_polygon": norm_poly}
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
        else:
            # Sync tracker_state custom_polygon strictly with st.restricted_polygon
            st.tracker_state["custom_polygon"] = st.restricted_polygon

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

    # Track rolling push FPS
    fps_times = getattr(st, "_push_fps_times", None)
    if fps_times is None:
        fps_times = []
        setattr(st, "_push_fps_times", fps_times)
    fps_times.append(now)
    cutoff = now - 2.5
    st._push_fps_times = [t for t in fps_times if t >= cutoff]
    if len(st._push_fps_times) > 1:
        span = st._push_fps_times[-1] - st._push_fps_times[0]
        if span > 0.05:
            st.fps_actual = round((len(st._push_fps_times) - 1) / span, 1)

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
            "fps": st.fps_actual,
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


def test_stream_url(url: str, timeout: float = 4.0) -> dict:
    """
    Tests connectivity to an IP camera stream URL.
    Probes WebCap HTML dashboards, direct MJPEG streams, and RTSP streams.
    Returns verified resolution, active stream URL, and stream format.
    """
    candidates = normalize_stream_url(url)
    if not candidates:
        return {"ok": False, "error": "No stream URL specified", "resolution": None, "format": None}

    # Fast TCP port reachability check to prevent slow OpenCV timeouts on unreachable hosts
    parsed = urllib.parse.urlparse(candidates[0])
    if parsed.scheme in ("http", "https", "rtsp") and parsed.hostname:
        default_port = 554 if parsed.scheme == "rtsp" else (443 if parsed.scheme == "https" else 80)
        port = parsed.port or default_port
        import socket
        try:
            with socket.create_connection((parsed.hostname, port), timeout=min(timeout, 2.0)):
                pass
        except Exception as conn_err:
            return {
                "ok": False,
                "error": f"Cannot connect to {parsed.hostname}:{port} ({conn_err}). Ensure your Android phone is on the same Wi-Fi/hotspot and WebCap / IP Webcam is running.",
                "resolution": None,
                "format": None,
            }

    last_error = "Cannot open stream"
    # Limit OpenCV probe to top candidates (e.g. extracted direct stream + primary endpoint)
    for cand in candidates[:4]:
        try:
            cap = cv2.VideoCapture(cand)
            cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, int(timeout * 1000))
            cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, int(timeout * 1000))

            if cap.isOpened():
                ok, frame = cap.read()
                cap.release()
                if ok and frame is not None and frame.size > 0:
                    h, w = frame.shape[:2]
                    cand_lower = cand.lower()
                    if cand_lower.startswith("rtsp://"):
                        fmt = "RTSP Stream"
                    elif any(k in cand_lower for k in ["/video", "/videofeed", "mjpeg", "mjpg", "/stream", "action=stream"]):
                        fmt = "MJPEG Stream"
                    elif "shot.jpg" in cand_lower or "snapshot" in cand_lower:
                        fmt = "JPEG Snapshot Feed"
                    else:
                        fmt = "HTTP Video Feed"

                    return {
                        "ok": True,
                        "error": None,
                        "resolution": [w, h],
                        "active_url": cand,
                        "format": fmt,
                        "message": f"Successfully verified {fmt} at {cand} ({w}x{h} px)",
                    }
                else:
                    last_error = f"Connected to {cand} but no valid video frame received"
            else:
                cap.release()
                last_error = f"Cannot open stream at {cand}"
        except Exception as e:
            last_error = str(e)

    return {
        "ok": False,
        "error": f"{last_error}. Ensure your Android phone is on the same Wi-Fi/hotspot, WebCap / IP Webcam is running, and the URL is reachable.",
        "resolution": None,
        "format": None,
    }
