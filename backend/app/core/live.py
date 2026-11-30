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

import json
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

from .detector import detect_frame, detect_persons_smart, save_evidence_frame, save_thumbnail, Detection
from .sms_service import (
    observe_camera_threats,
    reset_camera_sms_state,
    trigger_sms_for_incident_async,
)
from .threat_engine import analyze_frame_threats, draw_security_hud, ThreatEvent
from .video_recorder import get_video_recorder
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


def get_disconnected_jpeg(camera_name: str = "CAMERA", reason: str = "Stream Disconnected / Reconnecting") -> bytes:
    """Return a clean 640x480 overlay when a camera stream is disconnected or stalled."""
    img = np.full((480, 640, 3), 20, dtype=np.uint8)
    for y in range(0, 480, 40):
        cv2.line(img, (0, y), (640, y), (32, 32, 32), 1)
    for x in range(0, 640, 40):
        cv2.line(img, (x, 0), (x, 480), (32, 32, 32), 1)

    cv2.rectangle(img, (20, 20), (620, 460), (0, 0, 180), 2)
    cv2.putText(img, (camera_name or "CAMERA").upper(), (40, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 2, cv2.LINE_AA)
    cv2.putText(img, "[ NO LIVE SIGNAL ]", (210, 220),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(img, reason, (130, 265),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 180, 255), 1, cv2.LINE_AA)
    cv2.putText(img, "Verify phone IP, Wi-Fi/Hotspot & WebCap server", (135, 310),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (140, 140, 140), 1, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return bytes(buf) if ok else get_standby_jpeg()


# ─── Camera State Dataclass ──────────────────────────────────────────────────

@dataclass
class CameraStatus:
    cam_id: str
    name: str
    source_type: str          # "rtsp" | "webcam_push" | "webcam"
    source_url: str
    username: Optional[str] = None
    password: Optional[str] = None
    device_index: Optional[int] = None
    rotation: int = 0         # 0 | 90 | 180 | 270 degrees clockwise
    telemetry: dict = field(default_factory=dict) # Live AI telemetry state
    running: bool = False
    connected: bool = False
    connection_status: str = "OFFLINE"  # "CONFIGURED" | "CONNECTING" | "STREAMING" | "DEGRADED" | "OFFLINE"
    error: Optional[str] = None
    fps_actual: float = 0.0
    capture_fps: float = 0.0
    inference_fps: float = 0.0
    frame_count: int = 0
    last_frame_ts: float = 0.0
    last_frame_wall_time: float = 0.0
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
    full_raw_frame: Optional[np.ndarray] = None,
) -> tuple[list[dict], bytes]:
    """
    Executes YOLOv8 object detection + WatchNet Threat Engine.
    Saves verified threat incidents to SQLite with evidence images.
    Returns:
      (event_dicts_for_broadcast, annotated_jpeg_bytes)
    """
    s = get_settings()
    now = time.monotonic()

    # Determine camera role and zone configuration
    is_cam1 = (status.cam_id == "CAM01" or "CAM-01" in status.name or "CAM01" in status.name)
    has_zone = bool(status.restricted_polygon and len(status.restricted_polygon) >= 3)

    # 1. Run person-aware YOLO detection (with dim-light normalization & false-positive filtering)
    # Camera 1: Dedicated 640p person detection with optional unrotated sideways fallback.
    # Cameras 2-5: Fast 480p filtered detection for zone intrusion & visual HUD person boxes.
    t_det_0 = time.monotonic()
    raw_detections = detect_persons_smart(
        frame_bgr,
        conf=s.yolo_conf,
        imgsz=640 if is_cam1 else 480,
        try_sideways_fallback=(is_cam1 and status.rotation == 0 and (frame_idx % 3 == 0)),
        tracker_state=status.tracker_state,
    )
    det_latency_ms = (time.monotonic() - t_det_0) * 1000.0

    # 2. Run WatchNet Threat Engine with camera-specific roles:
    #    Camera 1: Person presence only
    #    Cameras 2-5: Zone Intrusion, Fall Detection, Fire Detection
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

    # 3. Build live AI Telemetry State for real-time frontend monitoring & diagnostics
    tracks = status.tracker_state.get("tracks", []) if not is_cam1 else status.tracker_state.get("person_tracks", [])
    active_persons = max(
        sum(1 for d in raw_detections if d.label.lower() == "person"),
        sum(1 for d in normal_objects if d.label.lower() == "person")
        + sum(1 for e in threat_events if e.threat_type in ("person_detected", "zone_intrusion", "fall_detected")),
    )
    zone_state = "No Zone Configured"
    if has_zone:
        any_in = any(t.get("in_zone", False) for t in tracks)
        zone_state = "INTRUSION CONFIRMED" if any_in else "Area Clear"

    pose_state = "Fall Detected" if any(e.threat_type == "fall_detected" for e in threat_events) else "Normal"
    fire_state = "Fire Detected" if any(e.threat_type == "fire" for e in threat_events) else "Clear"

    if any(e.threat_type == "fire" for e in threat_events):
        summary_text = "CRITICAL: Fire Detected!"
    elif any(e.threat_type == "fall_detected" for e in threat_events):
        summary_text = "CRITICAL: Person Fall Detected!"
    elif has_zone and zone_state == "INTRUSION CONFIRMED":
        summary_text = "WARNING: Restricted Area Entry"
    elif is_cam1:
        summary_text = f"{active_persons} Person(s) Visible" if active_persons > 0 else "No Person Detected"
    else:
        summary_text = (
            f"{active_persons} Person(s) Visible · Area Clear"
            if active_persons > 0
            else ("Area Clear · Monitoring Fire & Fall" if not has_zone else "All Clear · Monitoring Active")
        )

    status.telemetry = {
        "frame_idx": frame_idx,
        "rotation": getattr(status, "rotation", 0),
        "resolution": f"{frame_bgr.shape[1]}x{frame_bgr.shape[0]}",
        "persons_detected": active_persons,
        "active_tracks": len(tracks),
        "zone_status": zone_state,
        "pose_status": pose_state,
        "fire_status": fire_state,
        "threat_count": len(threat_events),
        "active_threat": threat_events[0].threat_type if threat_events else None,
        "det_latency_ms": round(det_latency_ms, 1),
        "summary": summary_text,
    }

    # 4. Render Annotated Security HUD Frame (only draw zone if camera has an explicitly configured polygon)
    annotated_frame = draw_security_hud(
        frame_bgr, normal_objects, threat_events,
        draw_zone=s.restricted_zone_enabled and not is_cam1 and has_zone,
        tracker_state=status.tracker_state,
        is_cam1=is_cam1
    )
    ok, buf = cv2.imencode(".jpg", annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
    annotated_jpeg = bytes(buf) if ok else get_standby_jpeg()

    # 5. Handle Incident Recording & Evidence Generation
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
        raw_rel = f"evidence/raw/{base_name}_raw.jpg"
        th_rel = f"thumbnails/{base_name}_thumb.jpg"

        evidence_abs = s.data_dir / ev_rel
        raw_abs = s.data_dir / raw_rel
        thumb_abs = s.data_dir / th_rel

        # Save annotated evidence image
        evidence_abs.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(evidence_abs), annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 88])

        # Save unannotated raw original evidence frame (preserving full resolution original if available)
        raw_abs.parent.mkdir(parents=True, exist_ok=True)
        raw_source = full_raw_frame if (full_raw_frame is not None and full_raw_frame.size > 0) else frame_bgr
        cv2.imwrite(str(raw_abs), raw_source, [cv2.IMWRITE_JPEG_QUALITY, 92])

        save_thumbnail(frame_bgr, thumb_abs)

        # Verify evidence image exists on disk before inserting DB record
        if not evidence_abs.exists() or evidence_abs.stat().st_size == 0:
            log.error("[%s] Evidence image write verification failed: %s", status.name, evidence_abs)
            continue

        x1, y1, x2, y2 = ev.bbox
        zone_info_str = json.dumps(status.restricted_polygon) if (status.restricted_polygon and ev.threat_type == "zone_intrusion") else ""

        # Store incident in SQLite DB
        with get_conn() as conn:
            conn.execute(
                """INSERT INTO incidents
                   (camera_name, threat_type, severity, confidence,
                    frame_number, timestamp_sec, evidence_path, raw_evidence_path, thumbnail_path,
                    bbox_x1, bbox_y1, bbox_x2, bbox_y2, notes, source, is_operational, provenance,
                    zone_info, video_status)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,'live', 1, 'operational', ?, 'pending')""",
                (
                    status.name, ev.threat_type, ev.severity,
                    round(ev.confidence, 4), frame_idx, round(ts_sec, 2),
                    ev_rel, raw_rel, th_rel,
                    round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1),
                    ev.details, zone_info_str,
                ),
            )
            incident_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]

        # Trigger event-driven video recording (pre-event buffer + post-event duration)
        video_rel = get_video_recorder().trigger_incident_recording(
            cam_id=status.cam_id,
            incident_id=incident_id,
            threat_type=ev.threat_type,
            ts_sec=ts_sec,
            camera_name=status.name,
        )

        # Dispatch Critical-Only SMS Alert (strictly non-blocking; ignores NORMAL/WARNING)
        trigger_sms_for_incident_async(
            incident_id=incident_id,
            camera_name=status.name,
            threat_type=ev.threat_type,
            severity=ev.severity,
            confidence=ev.confidence,
            details=ev.details,
        )

        log.info(
            "[DIAGNOSTIC] [%s #%d] Model: %s | Class: %s | Conf: %.1f%% | BBox: %s | Decision: ACCEPTED | Saved to DB: YES (Incident #%d, Frame: %s, Raw: %s, Video: %s)",
            status.name, frame_idx, ev.extra.get("model", ev.threat_type), ev.threat_type, ev.confidence * 100, ev.bbox, incident_id, ev_rel, raw_rel, video_rel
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
            "raw_evidence_path": raw_rel,
            "video_path": video_rel,
            "video_status": "recording" if video_rel else "none",
            "zone_info": zone_info_str,
            "incident_id": incident_id,
            "details": ev.details,
        }
        new_events.append(event_payload)
        log.warning(
            "ALERT [%s] %s (sev=%s conf=%.0f%%) id=%d video=%s",
            status.name, ev.label, ev.severity, ev.confidence * 100, incident_id, video_rel
        )

    # Update critical-condition duration/clear state without touching detection logic
    observe_camera_threats(status.name, threat_events)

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


def normalize_stream_url(
    url: str,
    username: Optional[str] = None,
    password: Optional[str] = None,
) -> list[str]:
    """
    Dynamically normalizes and resolves any user-supplied camera URL into candidate stream endpoints.
    Accepts arbitrary valid IP addresses, port numbers, protocols (HTTP, HTTPS, RTSP), and custom endpoints.
    Prioritizes the exact URL specified by the administrator as candidate #1.
    Injects authentication credentials if provided.
    """
    url = (url or "").strip()
    if not url:
        return []

    # If scheme missing, default to http://
    if not any(url.startswith(p) for p in ("http://", "https://", "rtsp://", "rtmp://")):
        url = "http://" + url

    # Inject username/password if provided and not already embedded in URL
    parsed = urllib.parse.urlsplit(url)
    if username and password and not parsed.username:
        u_q = urllib.parse.quote(username)
        p_q = urllib.parse.quote(password)
        netloc = f"{u_q}:{p_q}@{parsed.hostname}" + (f":{parsed.port}" if parsed.port else "")
        url = urllib.parse.urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment))
        parsed = urllib.parse.urlsplit(url)

    candidates: list[str] = [url]
    base = f"{parsed.scheme}://{parsed.netloc}"
    path = parsed.path.lower()

    # If RTSP stream, try as-is and common RTSP paths
    if url.startswith("rtsp://"):
        for ep in ["/h264_pcm.sdp", "/live", "/ch0", "/onvif1"]:
            cand = f"{base}{ep}"
            if cand not in candidates:
                candidates.append(cand)
        return candidates

    has_specific_endpoint = any(path.endswith(ext) or ext in path for ext in [
        ".mjpg", ".mjpeg", ".mp4", "/video", "/videofeed", "/stream", "/live", "/shot.jpg", "action=stream"
    ])

    if has_specific_endpoint:
        # User specified an explicit video endpoint: keep it as candidate #1, followed by common alternate routes
        for ep in ["/video", "/videofeed", "/mjpeg", "/stream", "/live", "/shot.jpg"]:
            cand = f"{base}{ep}"
            if cand not in candidates:
                candidates.append(cand)
        return candidates

    # If port was omitted from IP address, prioritize standard IP Webcam port 8080 and 4747
    if parsed.port is None and parsed.hostname:
        h = parsed.hostname
        for p in [8080, 4747]:
            for ep in ["/video", "/videofeed", "/mjpeg", "/stream"]:
                cand_p = f"{parsed.scheme}://{h}:{p}{ep}"
                if cand_p not in candidates:
                    candidates.append(cand_p)

    # Standard WebCap / Android IP Webcam endpoint matrix on given base URL
    for ep in [
        "/video", "/videofeed", "/mjpeg", "/stream", "/live",
        "/mjpg/video.mjpg", "/video.cgi", "/?action=stream", "/shot.jpg"
    ]:
        cand = f"{base}{ep}"
        if cand not in candidates:
            candidates.append(cand)

    # RTSP fallbacks if phone supports RTSP on same host
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8080
    candidates.append(f"rtsp://{host}:{port}/h264_pcm.sdp")
    candidates.append(f"rtsp://{host}:8554/live")

    return candidates


def detect_available_webcams(max_indices: int = 4) -> list[dict]:
    """
    Probes available DirectShow video capture devices on the Windows host machine.
    Returns status, verified resolution, and availability for each device index.
    """
    devices = []
    for idx in range(max_indices):
        try:
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if cap.isOpened():
                ok, frame = cap.read()
                cap.release()
                if ok and frame is not None and frame.size > 0:
                    h, w = frame.shape[:2]
                    devices.append({
                        "index": idx,
                        "name": f"Webcam Device #{idx} (DirectShow)",
                        "resolution": [w, h],
                        "available": True,
                        "status": "Ready",
                        "label": f"Webcam #{idx} ({w}x{h} px) — Ready",
                    })
                else:
                    devices.append({
                        "index": idx,
                        "name": f"Webcam Device #{idx}",
                        "resolution": None,
                        "available": False,
                        "status": "Busy / Permission Denied",
                        "label": f"Webcam #{idx} — Busy or Restricted",
                    })
            else:
                devices.append({
                    "index": idx,
                    "name": f"Webcam Device #{idx}",
                    "resolution": None,
                    "available": False,
                    "status": "Not Connected",
                    "label": f"Webcam #{idx} — Not Connected",
                })
        except Exception as e:
            devices.append({
                "index": idx,
                "name": f"Webcam Device #{idx}",
                "resolution": None,
                "available": False,
                "status": f"Error ({e})",
                "label": f"Webcam #{idx} — Error",
            })
    return devices


def discover_local_cameras(timeout_sec: float = 2.0) -> list[dict]:
    """
    Discovers compatible IP Webcam / WebCap devices on the local subnet or mobile hotspot.
    Strictly scans local private subnets (e.g. 192.168.137.x, 192.168.43.x, or current LAN).
    Never scans external or public networks.
    """
    import socket
    import concurrent.futures

    candidate_ips = set()

    # 1. Identify local private IPv4 addresses
    try:
        hostname = socket.gethostname()
        local_ips = socket.gethostbyname_ex(hostname)[2]
    except Exception:
        local_ips = ["127.0.0.1"]

    for ip in local_ips:
        if ip.startswith("10.") or ip.startswith("192.168.") or ip.startswith("172."):
            octets = ip.split(".")
            subnet_base = ".".join(octets[:3])
            # Check host range around own IP (e.g. +- 25 hosts)
            my_host = int(octets[3])
            for h in range(max(1, my_host - 30), min(255, my_host + 30)):
                if h != my_host:
                    candidate_ips.add(f"{subnet_base}.{h}")

    # 2. Always include Windows Mobile Hotspot and Android Hotspot standard ranges
    for h in range(1, 15):
        candidate_ips.add(f"192.168.137.{h}")
        candidate_ips.add(f"192.168.43.{h}")

    discovered = []

    def probe_device(ip: str, port: int):
        try:
            with socket.create_connection((ip, port), timeout=0.25):
                # Port is open, test HTTP endpoint
                url = f"http://{ip}:{port}/video"
                app_name = "Android IP Webcam" if port == 8080 else ("DroidCam" if port == 4747 else "IP Camera")
                return {
                    "ip": ip,
                    "port": port,
                    "url": url,
                    "app_name": app_name,
                    "format": "MJPEG Stream",
                    "status": "Available",
                }
        except Exception:
            return None

    probes = []
    ports_to_check = [8080, 4747]
    with concurrent.futures.ThreadPoolExecutor(max_workers=30) as executor:
        for ip in candidate_ips:
            for p in ports_to_check:
                probes.append(executor.submit(probe_device, ip, p))
        for fut in concurrent.futures.as_completed(probes):
            res = fut.result()
            if res is not None:
                discovered.append(res)

    return sorted(discovered, key=lambda x: (x["port"], x["ip"]))


# ─── RTSP / WebCap / IP Webcam Worker Thread ────────────────────────────────

class RtspWorker(threading.Thread):
    """
    Connects to Android WebCap / IP Webcam / RTSP stream via OpenCV.
    Decoupled Architecture:
      1. Background capture thread drains stream frames at full rate (zero network buffer lag)
         and updates display JPEG at high FPS (15-25+ FPS).
      2. AI worker thread runs Threat Engine on the newest frames without stalling the video feed.
      3. Automatically reconnects on network drop or phone sleep.
    """
    DETECT_INTERVAL_SEC = 0.20      # Target AI interval (~5 FPS AI per camera)
    HEARTBEAT_INTERVAL_SEC = 2.0    # UI status heartbeat
    RECONNECT_DELAY_SEC = 3.0       # Reconnect delay

    def __init__(self, status: CameraStatus, db_camera_id: int):
        super().__init__(daemon=True, name=f"worker-{status.cam_id}")
        self.status = status
        self.db_camera_id = db_camera_id
        self._raw_frame_lock = threading.Lock()
        self._capture_active = False
        self._ai_active = False
        self._frame_seq: int = 0
        self._last_frame_time: float = 0.0

        # Atomic handoff for AI worker (single-slot buffer: drops stale intermediate frames)
        self._pending_ai: Optional[tuple[np.ndarray, Optional[np.ndarray], int, float]] = None
        self._ai_event = threading.Event()

    def _capture_loop(self, cap: cv2.VideoCapture, start_ts: float) -> None:
        """Dedicated high-speed frame ingestion, HUD overlay, and display encoding loop."""
        s = self.status
        consecutive_failures = 0
        cap_count = 0
        cap_t0 = time.monotonic()
        is_cam1 = (s.cam_id == "CAM01" or "CAM-01" in s.name or "CAM01" in s.name)

        while s.running and self._capture_active:
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                consecutive_failures += 1
                if consecutive_failures >= 30:
                    log.warning("[%s] Frame read failed %d times consecutively, stream ended", s.cam_id, consecutive_failures)
                    break
                time.sleep(0.03)
                continue
            consecutive_failures = 0

            # ── 1. Apply hardware / phone camera rotation immediately at stream ingress ──
            if s.rotation == 90:
                frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
            elif s.rotation == 180:
                frame = cv2.rotate(frame, cv2.ROTATE_180)
            elif s.rotation == 270:
                frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

            now = time.monotonic()
            self._last_frame_time = now
            s.last_frame_ts = now
            s.last_frame_wall_time = time.time()
            self._frame_seq += 1
            frame_idx = self._frame_seq
            s.frame_count = frame_idx
            ts_sec = now - start_ts

            # High-res raw frame preserved for evidence
            full_raw = frame

            # Scale display/AI frame to max 640px width if larger
            h, w = frame.shape[:2]
            if w > 640:
                scale = 640.0 / w
                disp_w = 640
                disp_h = int(h * scale)
                display_frame = cv2.resize(frame, (disp_w, disp_h), interpolation=cv2.INTER_LINEAR)
            else:
                display_frame = frame

            # Feed to video recorder ring buffer (drastically reduces RAM usage)
            get_video_recorder().add_camera_frame(s.cam_id, display_frame, now)

            # Draw HUD using latest cached threats and detections
            has_zone = bool(s.restricted_polygon and len(s.restricted_polygon) >= 3)
            hud_frame = draw_security_hud(
                display_frame,
                s.cached_detections,
                s.cached_threats,
                draw_zone=get_settings().restricted_zone_enabled and not is_cam1 and has_zone,
                tracker_state=s.tracker_state,
                is_cam1=is_cam1,
            )

            # Fast JPEG encoding (~3-4ms on scaled frame)
            ok_enc, buf = cv2.imencode(".jpg", hud_frame, [cv2.IMWRITE_JPEG_QUALITY, 72])
            if ok_enc:
                with s.latest_jpeg_lock:
                    s.latest_jpeg = bytes(buf)

            # Atomically hand off frame to AI worker (drops old pending if not yet consumed)
            with self._raw_frame_lock:
                self._pending_ai = (display_frame, full_raw, frame_idx, ts_sec)
            self._ai_event.set()

            cap_count += 1
            if now - cap_t0 >= 2.0:
                s.capture_fps = round(cap_count / (now - cap_t0), 1)
                s.fps_actual = s.capture_fps
                s.connection_status = "DEGRADED" if (0 < s.capture_fps < 4.0) else "STREAMING"
                cap_count = 0
                cap_t0 = now

            time.sleep(0.005)

        self._capture_active = False

    def _ai_worker_loop(self) -> None:
        """Dedicated high-throughput AI inference thread running Threat Engine without stalling video."""
        s = self.status
        infer_count = 0
        infer_t0 = time.monotonic()
        import torch
        try:
            torch.set_num_threads(get_settings().torch_cpu_threads)
        except Exception:
            pass

        while s.running and self._ai_active:
            if not self._ai_event.wait(timeout=0.08):
                continue

            with self._raw_frame_lock:
                pending = self._pending_ai
                self._pending_ai = None
                self._ai_event.clear()

            if pending is None:
                continue

            display_frame, full_raw, frame_idx, ts_sec = pending
            now = time.monotonic()

            try:
                events, _ = _process_frame_ai(
                    s, self.db_camera_id, display_frame, frame_idx, ts_sec,
                    full_raw_frame=full_raw,
                )
                infer_count += 1
                for ev in events:
                    _broadcast(s.cam_id, ev)
            except Exception as exc:
                log.error("[%s] AI worker error on frame #%d: %s", s.cam_id, frame_idx, exc)

            elapsed = now - infer_t0
            if elapsed >= 1.5:
                s.inference_fps = round(infer_count / elapsed, 1)
                infer_count = 0
                infer_t0 = now

        self._ai_active = False

    def run(self) -> None:
        s = self.status
        log.info("[%s] Smart Home CCTV Worker starting for %s (type=%s)", s.cam_id, s.source_url, s.source_type)
        start_ts = time.monotonic()

        while s.running:
            is_laptop_webcam = (
                s.cam_id == "CAM05"
                or s.source_type in ("webcam", "webcam_hardware")
                or (isinstance(s.source_url, str) and s.source_url.strip() in ("webcam", "1", "0", "cam1", "cam0"))
            )

            # If not a local webcam and no URL provided, notify offline
            if not is_laptop_webcam and (not s.source_url or not s.source_url.strip()):
                s.connected = False
                s.connection_status = "OFFLINE"
                s.error = "No stream URL configured. Click the gear icon to set phone IP/URL."
                with s.latest_jpeg_lock:
                    s.latest_jpeg = get_disconnected_jpeg(s.name, "No Stream URL Configured")
                _broadcast(s.cam_id, {
                    "type": "status",
                    "cam_id": s.cam_id,
                    "status": "OFFLINE",
                    "connected": False,
                    "error": s.error,
                    "capture_fps": 0.0,
                    "inference_fps": 0.0,
                })
                time.sleep(self.RECONNECT_DELAY_SEC)
                continue

            cap = None
            opened = False
            effective_url = s.source_url

            # ── Case A: Local Laptop Hardware Webcam (DirectShow) ───
            if is_laptop_webcam:
                s.connection_status = "CONNECTING"
                _broadcast(s.cam_id, {
                    "type": "status",
                    "cam_id": s.cam_id,
                    "status": "CONNECTING",
                    "connected": False,
                    "error": "Connecting to laptop webcam...",
                })
                preferred_idx = s.device_index if s.device_index is not None else 1
                probe_indices = [preferred_idx] + [i for i in [1, 0, 2] if i != preferred_idx]
                for cam_idx in probe_indices:
                    try:
                        test_cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
                        if test_cap.isOpened():
                            ok, initial_frame = test_cap.read()
                            if ok and initial_frame is not None and initial_frame.size > 0:
                                cap = test_cap
                                effective_url = f"webcam:{cam_idx}"
                                opened = True
                                break
                            test_cap.release()
                    except Exception as cam_err:
                        log.debug("[%s] Webcam index %d open error: %s", s.cam_id, cam_idx, cam_err)

                if not opened or cap is None:
                    s.connected = False
                    s.connection_status = "OFFLINE"
                    s.error = f"Cannot open laptop webcam (index {preferred_idx}). Check Windows camera privacy permissions or close apps using the webcam."
                    with s.latest_jpeg_lock:
                        s.latest_jpeg = get_disconnected_jpeg(s.name, "Webcam Busy / Permission Denied")
                    _broadcast(s.cam_id, {
                        "type": "status",
                        "cam_id": s.cam_id,
                        "status": "OFFLINE",
                        "connected": False,
                        "error": s.error,
                        "capture_fps": 0.0,
                        "inference_fps": 0.0,
                    })
                    time.sleep(self.RECONNECT_DELAY_SEC)
                    continue

            # ── Case B: Remote Phone IP Camera (RTSP / MJPEG) ─────────
            else:
                s.connection_status = "CONNECTING"
                _broadcast(s.cam_id, {
                    "type": "status",
                    "cam_id": s.cam_id,
                    "status": "CONNECTING",
                    "connected": False,
                    "error": "Connecting to IP stream...",
                })

                candidates = normalize_stream_url(s.source_url, username=s.username, password=s.password)
                effective_url = candidates[0] if candidates else s.source_url

                for cand in candidates[:4]:
                    if not s.running:
                        break
                    try:
                        test_cap = cv2.VideoCapture(cand, cv2.CAP_FFMPEG)
                        test_cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 4000)
                        test_cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 4000)
                        test_cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

                        if test_cap.isOpened():
                            ok, initial_frame = test_cap.read()
                            if ok and initial_frame is not None and initial_frame.size > 0:
                                cap = test_cap
                                effective_url = cand
                                opened = True
                                break
                            test_cap.release()
                    except Exception as cv_e:
                        log.debug("[%s] Error opening candidate %s: %s", s.cam_id, cand, cv_e)

                if not opened or cap is None:
                    s.connected = False
                    s.connection_status = "OFFLINE"
                    s.error = f"Cannot decode stream from {effective_url}. Ensure IP Webcam server is running and endpoint is accessible."
                    with s.latest_jpeg_lock:
                        s.latest_jpeg = get_disconnected_jpeg(s.name, "Stream Unreachable / Check Phone")
                    _broadcast(s.cam_id, {
                        "type": "status",
                        "cam_id": s.cam_id,
                        "status": "OFFLINE",
                        "connected": False,
                        "error": s.error,
                        "capture_fps": 0.0,
                        "inference_fps": 0.0,
                    })
                    time.sleep(self.RECONNECT_DELAY_SEC)
                    continue

            # ── Stream Successfully Connected ────────────────────────
            s.connected = True
            s.connection_status = "STREAMING"
            s.error = None
            _broadcast(s.cam_id, {
                "type": "status",
                "cam_id": s.cam_id,
                "status": "STREAMING",
                "connected": True,
                "error": None,
                "active_url": effective_url,
                "capture_fps": s.capture_fps,
                "inference_fps": s.inference_fps,
            })
            log.info("[%s] Successfully connected to live stream: %s", s.cam_id, effective_url)

            # Start high-speed stream capture thread and AI worker thread
            self._capture_active = True
            self._ai_active = True
            self._last_frame_time = time.monotonic()

            capture_thread = threading.Thread(
                target=self._capture_loop,
                args=(cap, start_ts),
                daemon=True,
                name=f"cap-{s.cam_id}"
            )
            ai_thread = threading.Thread(
                target=self._ai_worker_loop,
                daemon=True,
                name=f"ai-{s.cam_id}"
            )
            capture_thread.start()
            ai_thread.start()

            last_heartbeat = 0.0

            try:
                while s.running and self._capture_active:
                    now = time.monotonic()

                    # Stream stall watchdog: if no fresh frame arrived for > 3.5s, drop and reconnect
                    if self._last_frame_time > 0 and (now - self._last_frame_time > 3.5):
                        log.warning("[%s] Stream stalled: no frame received for %.1fs. Triggering reconnect.", s.cam_id, now - self._last_frame_time)
                        s.connected = False
                        s.connection_status = "OFFLINE"
                        s.error = f"Camera stream stalled (no frame for {round(now - self._last_frame_time, 1)}s). Reconnecting..."
                        s.capture_fps = 0.0
                        s.inference_fps = 0.0
                        with s.latest_jpeg_lock:
                            s.latest_jpeg = get_disconnected_jpeg(s.name, "Stream Stalled / Reconnecting...")
                        _broadcast(s.cam_id, {
                            "type": "status",
                            "cam_id": s.cam_id,
                            "status": "OFFLINE",
                            "connected": False,
                            "error": s.error,
                            "capture_fps": 0.0,
                            "inference_fps": 0.0,
                        })
                        break

                    # Periodic Heartbeat
                    if now - last_heartbeat >= self.HEARTBEAT_INTERVAL_SEC:
                        last_heartbeat = now
                        cur_status = "DEGRADED" if (0 < s.capture_fps < 4.0) else ("STREAMING" if s.capture_fps >= 4.0 else "OFFLINE")
                        s.connection_status = cur_status
                        _broadcast(s.cam_id, {
                            "type": "heartbeat",
                            "cam_id": s.cam_id,
                            "status": cur_status,
                            "frame": s.frame_count,
                            "fps": s.capture_fps if s.capture_fps > 0 else s.fps_actual,
                            "capture_fps": s.capture_fps,
                            "inference_fps": s.inference_fps,
                            "last_frame_ts": round(s.last_frame_wall_time, 2),
                            "ts": round(now - start_ts, 1),
                        })

                    time.sleep(0.1)

            finally:
                self._capture_active = False
                self._ai_active = False
                self._ai_event.set()
                if capture_thread.is_alive():
                    capture_thread.join(timeout=1.5)
                if ai_thread.is_alive():
                    ai_thread.join(timeout=1.5)
                if cap is not None:
                    cap.release()
                if s.running:
                    s.connected = False
                    s.connection_status = "OFFLINE"
                    s.capture_fps = 0.0
                    s.inference_fps = 0.0
                    s.error = "Camera stream disconnected. Reconnecting..."
                    with s.latest_jpeg_lock:
                        s.latest_jpeg = get_disconnected_jpeg(s.name, "Stream Disconnected / Reconnecting...")
                    _broadcast(s.cam_id, {
                        "type": "status",
                        "cam_id": s.cam_id,
                        "status": "OFFLINE",
                        "connected": False,
                        "error": s.error,
                        "capture_fps": 0.0,
                        "inference_fps": 0.0,
                    })
                    time.sleep(self.RECONNECT_DELAY_SEC)

        s.running = False
        s.connected = False
        s.connection_status = "OFFLINE"
        s.capture_fps = 0.0
        s.inference_fps = 0.0
        get_video_recorder().finalize_camera(s.cam_id)
        _broadcast(s.cam_id, {
            "type": "status",
            "cam_id": s.cam_id,
            "status": "OFFLINE",
            "connected": False,
            "error": None,
            "capture_fps": 0.0,
            "inference_fps": 0.0,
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
                "username": st.username,
                "device_index": st.device_index,
                "has_password": bool(st.password),
                "running": st.running,
                "connected": st.connected,
                "connection_status": st.connection_status,
                "error": st.error,
                "fps": st.capture_fps if st.capture_fps > 0 else st.fps_actual,
                "capture_fps": st.capture_fps,
                "inference_fps": st.inference_fps,
                "frame_count": st.frame_count,
                "last_frame_ts": st.last_frame_wall_time,
                "inference_status": "ACTIVE" if (st.connected and st.capture_fps > 0 and st.inference_running) else "STANDBY",
                "inference_error": st.inference_error,
                "last_inference_ts": st.last_inference_ts,
                "total_detections_count": st.total_detections_count,
                "last_incident": st.last_incident,
                "rotation": getattr(st, "rotation", 0),
                "telemetry": getattr(st, "telemetry", {}),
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
    username: Optional[str] = None,
    password: Optional[str] = None,
    device_index: Optional[int] = None,
    rotation: int = 0,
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
            username=username,
            password=password,
            device_index=device_index,
            rotation=int(rotation) % 360,
            running=True,
            connected=False,
            connection_status="CONNECTING",
            restricted_polygon=norm_poly,
            tracker_state=init_tracker,
        )
        _cameras[cam_id] = st

    # Spawn independent worker thread for both RTSP/IP streams and direct laptop webcam
    worker = RtspWorker(st, db_camera_id)
    worker.start()

    return {"ok": True, "cam_id": cam_id}


def set_camera_rotation(cam_id: str, rotation: int) -> dict:
    """Updates rotation (0, 90, 180, 270) for a camera live and persists to DB."""
    valid_rot = (int(rotation) % 360)
    if valid_rot not in (0, 90, 180, 270):
        valid_rot = 0
    with _cameras_lock:
        st = _cameras.get(cam_id)
        if st is not None:
            st.rotation = valid_rot
    # Persist to database
    with get_conn() as conn:
        conn.execute("UPDATE cameras SET rotation=? WHERE name LIKE ? OR name=?", (valid_rot, f"%{cam_id}%", cam_id))
    _broadcast(cam_id, {
        "type": "rotation",
        "cam_id": cam_id,
        "rotation": valid_rot,
    })
    log.info("[%s] Camera rotation updated to %d°", cam_id, valid_rot)
    return {"ok": True, "cam_id": cam_id, "rotation": valid_rot}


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
            # Reset zone evaluation state and tracks so the new polygon evaluates cleanly immediately
            st.tracker_state["zone_eval_count"] = 0
            st.tracker_state["suppressed_zone_anchors"] = []
            st.tracker_state["tracks"] = []


def stop_camera(cam_id: str) -> dict:
    with _cameras_lock:
        st = _cameras.get(cam_id)
        if not st:
            return {"ok": False, "error": "Camera not found"}
        st.running = False
        st.connected = False
    get_video_recorder().finalize_camera(cam_id)
    reset_camera_sms_state(st.name, reason="monitoring_stopped")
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
                rot = row["rotation"] if "rotation" in row.keys() else 0
                st = CameraStatus(
                    cam_id=cam_id,
                    name=row["name"],
                    source_type=row["source_type"],
                    source_url=row["source_url"] or "",
                    running=True,
                    connected=True,
                    rotation=int(rot) % 360,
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

    # Apply camera rotation if configured (0, 90, 180, 270)
    if st.rotation == 90:
        frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    elif st.rotation == 180:
        frame = cv2.rotate(frame, cv2.ROTATE_180)
    elif st.rotation == 270:
        frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

    now = time.monotonic()
    st.frame_count += 1
    st.last_frame_ts = now
    st.connected = True
    st.error = None
    # Scale display frame to 640px width if larger, while preserving full raw frame for evidence
    h, w = frame.shape[:2]
    full_raw = frame
    if w > 640:
        scale = 640.0 / w
        display_frame = cv2.resize(frame, (640, int(h * scale)), interpolation=cv2.INTER_LINEAR)
    else:
        display_frame = frame

    get_video_recorder().add_camera_frame(st.cam_id, display_frame, now)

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
            st, db_camera_id, display_frame, st.frame_count, now, full_raw_frame=full_raw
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
    if not st.connected:
        return get_disconnected_jpeg(st.name, st.error or "Camera stream offline")
    with st.latest_jpeg_lock:
        return st.latest_jpeg if st.latest_jpeg is not None else get_standby_jpeg()


def test_stream_url(
    url: str,
    username: Optional[str] = None,
    password: Optional[str] = None,
    device_index: Optional[int] = None,
    timeout: float = 4.0,
) -> dict:
    """
    Tests connectivity to an IP camera stream URL or laptop webcam device.
    Probes WebCap HTML dashboards, direct MJPEG streams, RTSP streams, and local hardware webcams.
    Returns verified resolution, active stream URL, stream format, latency, and frame arrival confirmation.
    """
    url_clean = (url or "").strip()

    # 1. Check if testing local laptop hardware webcam
    if device_index is not None or url_clean.lower() in ("webcam", "webcam:1", "webcam:0", "1", "0", "cam1", "cam0", "webcam_push", "cam05"):
        preferred_idx = device_index if device_index is not None else (0 if url_clean in ("0", "webcam:0") else 1)
        probe_indices = [preferred_idx] + [i for i in [1, 0, 2] if i != preferred_idx]
        for idx in probe_indices:
            try:
                t0 = time.time()
                cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
                if cap.isOpened():
                    ok, frame = cap.read()
                    cap.release()
                    if ok and frame is not None and frame.size > 0:
                        h, w = frame.shape[:2]
                        latency_ms = int((time.time() - t0) * 1000)
                        return {
                            "ok": True,
                            "error": None,
                            "resolution": [w, h],
                            "active_url": f"webcam:{idx}",
                            "format": f"DirectShow Webcam Index {idx}",
                            "latency_ms": latency_ms,
                            "message": f"Successfully verified laptop webcam (Index {idx}) at {w}x{h} px ({latency_ms}ms)",
                        }
            except Exception as cam_err:
                pass
        return {
            "ok": False,
            "error": f"Cannot open laptop webcam (preferred index {preferred_idx}). Check Windows camera privacy settings or close other applications using the webcam.",
            "resolution": None,
            "format": None,
        }

    if not url_clean:
        return {"ok": False, "error": "No stream URL specified", "resolution": None, "format": None}

    # 2. Network IP camera candidate resolution
    candidates = normalize_stream_url(url_clean, username=username, password=password)
    if not candidates:
        return {"ok": False, "error": "Invalid or unparseable stream URL", "resolution": None, "format": None}

    last_error = "Cannot open stream"
    # Fast TCP port reachability check (non-blocking fallback)
    parsed = urllib.parse.urlparse(candidates[0])
    if parsed.scheme in ("http", "https", "rtsp") and parsed.hostname:
        default_port = 554 if parsed.scheme == "rtsp" else 8080
        port = parsed.port or default_port
        import socket
        try:
            with socket.create_connection((parsed.hostname, port), timeout=min(timeout, 2.0)):
                pass
        except Exception as conn_err:
            last_error = f"Cannot connect to {parsed.hostname}:{port} ({conn_err})"
            log.debug("Socket check note for %s:%d (%s). Trying OpenCV directly.", parsed.hostname, port, conn_err)

    # Test candidate endpoints using CAP_FFMPEG backend
    for cand in candidates[:4]:
        try:
            t0 = time.time()
            cap = cv2.VideoCapture(cand, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, int(timeout * 1000))
            cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, int(timeout * 1000))
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            if cap.isOpened():
                ok, frame = cap.read()
                cap.release()
                if ok and frame is not None and frame.size > 0:
                    h, w = frame.shape[:2]
                    latency_ms = int((time.time() - t0) * 1000)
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
                        "latency_ms": latency_ms,
                        "message": f"Successfully verified {fmt} at {cand} ({w}x{h} px, {latency_ms}ms)",
                    }
                else:
                    last_error = f"Connected to {cand} but no valid video frame received"
            else:
                last_error = f"OpenCV could not open stream from {cand}"
        except Exception as cv_e:
            last_error = str(cv_e)

    return {
        "ok": False,
        "error": f"Cannot connect or decode stream from '{url_clean}' ({last_error}). Ensure the phone is connected, IP Webcam server is running, and credentials (if any) are correct.",
        "resolution": None,
        "format": None,
    }
