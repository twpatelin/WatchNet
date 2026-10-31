"""
WatchNet — Live camera management API.

REST:
  GET    /api/live/cameras              List all configured cameras + live status
  POST   /api/live/cameras              Create / configure a camera
  PUT    /api/live/cameras/{cam_id}     Update camera config
  DELETE /api/live/cameras/{cam_id}     Remove camera

  POST   /api/live/cameras/{cam_id}/start    Start monitoring
  POST   /api/live/cameras/{cam_id}/stop     Stop monitoring
  POST   /api/live/cameras/{cam_id}/test     Test stream URL (RTSP cameras)

  GET    /api/live/cameras/{cam_id}/snapshot   Latest JPEG frame (for <img> polling)
  POST   /api/live/cameras/{cam_id}/frame      Push webcam frame from browser

WebSocket:
  WS     /api/live/cameras/{cam_id}/ws         Real-time events (status, detection, heartbeat)
"""
from __future__ import annotations

import json
import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, WebSocket, WebSocketDisconnect, status
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel
import asyncio

from ..auth import get_current_user, require_operator
from ..database import get_conn
from ..core.live import (
    get_all_cameras, start_camera, stop_camera,
    push_webcam_frame, get_snapshot, test_stream_url,
    subscribe, unsubscribe, set_camera_zone, set_camera_rotation,
    detect_available_webcams, discover_local_cameras,
    _cameras, _cameras_lock,
)

log = logging.getLogger("watchnet.api.live")
router = APIRouter(tags=["live"])

# ─── Default camera definitions ─────────────────────────────────────────────
# These match the five WatchNet cameras required by the brief.
# Only IDs and names are hardcoded; URLs are always user-configured.
DEFAULT_CAMERAS = [
    {"cam_id": "CAM01", "name": "WATCHNET-CAM-01", "location": "Phone 1",    "source_type": "rtsp"},
    {"cam_id": "CAM02", "name": "WATCHNET-CAM-02", "location": "Phone 2",    "source_type": "rtsp"},
    {"cam_id": "CAM03", "name": "WATCHNET-CAM-03", "location": "Phone 3",    "source_type": "rtsp"},
    {"cam_id": "CAM04", "name": "WATCHNET-CAM-04", "location": "Phone 4",    "source_type": "rtsp"},
    {"cam_id": "CAM05", "name": "WATCHNET-CAM-05", "location": "Laptop Webcam", "source_type": "webcam_push"},
]


def _ensure_default_cameras() -> None:
    """Insert default camera rows on first startup if not present."""
    with get_conn() as conn:
        for cam in DEFAULT_CAMERAS:
            existing = conn.execute(
                "SELECT id FROM cameras WHERE name=?", (cam["name"],)
            ).fetchone()
            if existing is None:
                conn.execute(
                    "INSERT INTO cameras (name, location, source_type, source_url, active) VALUES (?,?,?,?,?)",
                    (cam["name"], cam["location"], cam["source_type"], "", 1),
                )


# ─── Schemas ────────────────────────────────────────────────────────────────

class CameraConfig(BaseModel):
    name: Optional[str] = None
    source_url: str = ""       # Dynamic RTSP / MJPEG / WebCap URL for phone cameras
    location: str = ""
    active: bool = True
    username: Optional[str] = None
    password: Optional[str] = None
    device_index: Optional[int] = None
    rotation: Optional[int] = None  # 0 | 90 | 180 | 270 degrees


class RotateRequest(BaseModel):
    rotation: Optional[int] = None
    step: Optional[int] = 90


class TestUrlRequest(BaseModel):
    url: Optional[str] = None
    username: Optional[str] = None
    password: Optional[str] = None
    device_index: Optional[int] = None


class StartRequest(BaseModel):
    source_url: Optional[str] = None   # override DB value if provided
    username: Optional[str] = None
    password: Optional[str] = None
    device_index: Optional[int] = None


class ZoneUpdate(BaseModel):
    polygon: list[list[float]] = []    # list of [x, y] coordinates in 0.0-1.0 range


# ─── Polygon Geometry Validation ─────────────────────────────────────────────

def _segments_intersect(
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    p4: tuple[float, float],
) -> bool:
    """Check if line segment p1-p2 strictly intersects line segment p3-p4."""
    def ccw(a, b, c):
        return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])

    return (ccw(p1, p3, p4) != ccw(p2, p3, p4)) and (ccw(p1, p2, p3) != ccw(p1, p2, p4))


def validate_and_clean_polygon(poly: list) -> list[list[float]]:
    """
    Validates that a restricted polygon is simple, non-self-intersecting, and has valid bounds.
    Removes duplicate vertices and rejects crossing edges.
    """
    if not poly:
        return []

    # 1. Coordinate range validation & consecutive deduplication
    dedup: list[list[float]] = []
    for pt in poly:
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            raise HTTPException(status_code=400, detail="Each vertex must contain [x, y] coordinates.")
        try:
            x = float(pt[0])
            y = float(pt[1])
        except (ValueError, TypeError):
            raise HTTPException(status_code=400, detail="Vertex coordinates must be numbers.")

        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise HTTPException(status_code=400, detail="Polygon coordinates must be normalized within [0.0, 1.0] range.")

        rx, ry = round(x, 4), round(y, 4)
        if not dedup or (abs(rx - dedup[-1][0]) > 0.005 or abs(ry - dedup[-1][1]) > 0.005):
            dedup.append([rx, ry])

    # Deduplicate closing vertex if identical to first
    if len(dedup) > 1 and abs(dedup[0][0] - dedup[-1][0]) <= 0.005 and abs(dedup[0][1] - dedup[-1][1]) <= 0.005:
        dedup.pop()

    if len(dedup) < 3:
        raise HTTPException(
            status_code=400,
            detail="Restricted zone polygon requires at least 3 vertices."
        )

    # 2. Non-zero area check (shoelace formula)
    n = len(dedup)
    area2 = 0.0
    for i in range(n):
        x1, y1 = dedup[i]
        x2, y2 = dedup[(i + 1) % n]
        area2 += (x1 * y2 - x2 * y1)
    area = abs(area2) / 2.0
    if area < 0.001:
        raise HTTPException(
            status_code=400,
            detail="Polygon area is too small or vertices are collinear. Please draw an open enclosed area."
        )

    # 3. Simplicity check: no two non-adjacent edges may intersect
    for i in range(n):
        p1 = (dedup[i][0], dedup[i][1])
        p2 = (dedup[(i + 1) % n][0], dedup[(i + 1) % n][1])
        for j in range(i + 1, n):
            # Adjacent edges share a vertex, skip
            if abs(i - j) <= 1 or (i == 0 and j == n - 1):
                continue
            p3 = (dedup[j][0], dedup[j][1])
            p4 = (dedup[(j + 1) % n][0], dedup[(j + 1) % n][1])
            if _segments_intersect(p1, p2, p3, p4):
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid polygon: Edges {i + 1} and {j + 1} cross or self-intersect. Please place vertices in sequential order."
                )

    return dedup


# ─── Helpers ────────────────────────────────────────────────────────────────

def _get_camera_row(cam_name_or_id: str):
    """Look up camera row by name (WATCHNET-CAM-XX) or DB id."""
    with get_conn() as conn:
        # Try by name
        row = conn.execute(
            "SELECT * FROM cameras WHERE name=?", (cam_name_or_id,)
        ).fetchone()
        if row is None:
            # Try by DB id
            try:
                row = conn.execute(
                    "SELECT * FROM cameras WHERE id=?", (int(cam_name_or_id),)
                ).fetchone()
            except (ValueError, TypeError):
                pass
    return row


def _cam_id_from_name(name: str) -> str:
    """Convert 'WATCHNET-CAM-01' → 'CAM01'."""
    return name.replace("WATCHNET-", "").replace("-", "")


# ─── Endpoints ──────────────────────────────────────────────────────────────

@router.get("/cameras")
def list_cameras(
    operational_only: bool = Query(True),
    user: dict = Depends(get_current_user)
):
    """
    Return operational camera definitions (CAM-01 through CAM-05) with their live status overlay.
    Pass operational_only=False to inspect test fixtures or legacy configurations.
    """
    _ensure_default_cameras()
    live_status = {c["cam_id"]: c for c in get_all_cameras()}

    with get_conn() as conn:
        if operational_only:
            rows = conn.execute(
                "SELECT * FROM cameras WHERE is_operational = 1 ORDER BY name"
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM cameras ORDER BY name"
            ).fetchall()

    result = []
    for row in rows:
        cam_id = _cam_id_from_name(row["name"])
        live = live_status.get(cam_id, {})
        zone_raw = row["restricted_zone"] if "restricted_zone" in row.keys() else ""
        zone = None
        if zone_raw and zone_raw.strip():
            try:
                zone = json.loads(zone_raw)
            except Exception:
                zone = None

        is_cam1 = ("CAM-01" in row["name"] or "CAM01" in row["name"] or cam_id == "CAM01")
        has_zone_configured = bool(zone and len(zone) >= 3)
        if is_cam1:
            assigned = ["Person Presence (YOLOv8n)"]
        else:
            assigned = ["Fall Detection (Pose)", "Fire Detection"]
            if has_zone_configured:
                assigned.insert(0, f"Zone Intrusion ({len(zone)} pts)")
            else:
                assigned.append("Zone Intrusion (Disabled - No Zone)")
        conn_st = live.get("connection_status", "OFFLINE")
        if not live.get("running"):
            capture_status = "ready" if row["source_type"] == "webcam_push" else "disconnected"
            has_source = bool(
                row["source_url"]
                or row["source_type"] == "webcam_push"
                or ("device_index" in row.keys() and row["device_index"] is not None)
            )
            conn_st = "CONFIGURED" if has_source else "OFFLINE"
        elif conn_st in ("STREAMING", "DEGRADED"):
            capture_status = "streaming"
        elif conn_st == "CONNECTING":
            capture_status = "connecting"
        else:
            capture_status = "error" if live.get("error") else "disconnected"

        result.append({
            "id": row["id"],
            "cam_id": cam_id,
            "name": row["name"],
            "location": row["location"],
            "source_type": row["source_type"],
            "source_url": row["source_url"],
            "username": row["username"] if "username" in row.keys() else "",
            "has_password": bool(row["password"]) if "password" in row.keys() and row["password"] else False,
            "device_index": row["device_index"] if "device_index" in row.keys() else None,
            "rotation": live.get("rotation", row["rotation"] if "rotation" in row.keys() else 0),
            "restricted_zone": zone,
            "active": bool(row["active"]),
            "is_operational": bool(row["is_operational"]) if "is_operational" in row.keys() else True,
            # Live overlay & Diagnostics
            "running": live.get("running", False),
            "connected": live.get("connected", False),
            "connection_status": conn_st,
            "error": live.get("error"),
            "fps": live.get("fps", 0.0),
            "capture_fps": live.get("capture_fps", 0.0),
            "inference_fps": live.get("inference_fps", 0.0),
            "frame_count": live.get("frame_count", 0),
            "inference_status": live.get("inference_status", "STANDBY"),
            "inference_error": live.get("inference_error"),
            "capture_status": capture_status,
            "assigned_detectors": assigned,
            "last_inference_time": live.get("last_inference_ts", 0.0),
            "detections_count": live.get("total_detections_count", 0),
            "last_incident": live.get("last_incident"),
            "telemetry": live.get("telemetry", {}),
        })
    return result


@router.put("/cameras/{cam_name}")
def update_camera(
    cam_name: str,
    cfg: CameraConfig,
    user: dict = Depends(require_operator),
):
    """Update a camera's name, stream URL, location, username, password, device_index, and active settings."""
    with get_conn() as conn:
        row = _get_camera_row(cam_name)
        if row is None:
            raise HTTPException(status_code=404, detail=f"Camera '{cam_name}' not found")
        new_name = cfg.name.strip() if cfg.name and cfg.name.strip() else row["name"]
        new_user = cfg.username.strip() if cfg.username is not None else (row["username"] if "username" in row.keys() else "")
        new_pass = cfg.password if cfg.password is not None else (row["password"] if "password" in row.keys() else "")
        new_idx = cfg.device_index if cfg.device_index is not None else (row["device_index"] if "device_index" in row.keys() else None)
        new_rot = (int(cfg.rotation) % 360) if cfg.rotation is not None else (row["rotation"] if "rotation" in row.keys() else 0)
        conn.execute(
            "UPDATE cameras SET name=?, source_url=?, location=?, active=?, username=?, password=?, device_index=?, rotation=? WHERE id=?",
            (new_name, cfg.source_url.strip(), cfg.location.strip(), int(cfg.active), new_user, new_pass, new_idx, new_rot, row["id"]),
        )
    cam_id = _cam_id_from_name(cam_name)
    with _cameras_lock:
        st = _cameras.get(cam_id)
        if st is not None:
            st.source_url = cfg.source_url.strip()
            st.username = new_user
            st.password = new_pass
            st.device_index = new_idx
            st.rotation = new_rot
            if cfg.name and cfg.name.strip():
                st.name = cfg.name.strip()
    return {"message": "Camera updated successfully", "name": new_name}


@router.post("/cameras/{cam_name}/test")
def test_camera_url(
    cam_name: str,
    req: TestUrlRequest = TestUrlRequest(),
    user: dict = Depends(require_operator),
):
    """
    Test the configured RTSP / WebCap / MJPEG URL or local webcam for this camera.
    Opens the stream/webcam, reads one frame, and returns the result.
    Does NOT start monitoring — just validates the connection.
    """
    row = _get_camera_row(cam_name)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Camera '{cam_name}' not found")

    test_url = (req.url if req.url is not None else (row["source_url"] or "")).strip()
    test_user = (req.username if req.username is not None else (row["username"] if "username" in row.keys() else "")).strip()
    test_pass = req.password if req.password is not None else (row["password"] if "password" in row.keys() else "")
    test_idx = req.device_index if req.device_index is not None else (row["device_index"] if "device_index" in row.keys() else None)

    if row["source_type"] == "webcam_push" and not test_url:
        test_url = "webcam"

    if not test_url and test_idx is None:
        raise HTTPException(status_code=400, detail="No stream URL or device index provided or configured for this camera")

    result = test_stream_url(
        url=test_url,
        username=test_user,
        password=test_pass,
        device_index=test_idx,
        timeout=4.0,
    )
    return result


@router.post("/cameras/{cam_name}/start")
def start_monitoring(
    cam_name: str,
    req: StartRequest = StartRequest(),
    user: dict = Depends(require_operator),
):
    """Start monitoring a camera. For RTSP cameras, opens the stream thread."""
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM cameras WHERE name=?", (cam_name,)
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Camera '{cam_name}' not found")

    source_url = (req.source_url if req.source_url is not None else (row["source_url"] or "")).strip()
    username = (req.username if req.username is not None else (row["username"] if "username" in row.keys() else "")).strip()
    password = req.password if req.password is not None else (row["password"] if "password" in row.keys() else "")
    device_index = req.device_index if req.device_index is not None else (row["device_index"] if "device_index" in row.keys() else None)
    source_type = row["source_type"]
    cam_id = _cam_id_from_name(cam_name)

    if source_type == "rtsp" and not source_url:
        raise HTTPException(
            status_code=400,
            detail="Configure the stream URL before starting this camera.",
        )

    zone_raw = row["restricted_zone"] if "restricted_zone" in row.keys() else ""
    poly = None
    if zone_raw and zone_raw.strip():
        try:
            poly = json.loads(zone_raw)
        except Exception:
            poly = None

    rotation = row["rotation"] if "rotation" in row.keys() else 0

    result = start_camera(
        cam_id=cam_id,
        name=cam_name,
        source_type=source_type,
        source_url=source_url,
        db_camera_id=row["id"],
        restricted_polygon=poly,
        username=username,
        password=password,
        device_index=device_index,
        rotation=rotation,
    )
    if not result["ok"]:
        raise HTTPException(status_code=409, detail=result["error"])
    return {"message": f"Monitoring started for {cam_name}", "cam_id": cam_id}


@router.post("/cameras/{cam_name}/rotate")
def rotate_camera_endpoint(
    cam_name: str,
    req: RotateRequest = RotateRequest(),
    user: dict = Depends(require_operator),
):
    """
    Rotates a camera's incoming stream (0, 90, 180, 270 degrees clockwise).
    Immediately updates in-memory live stream orientation and persists to SQLite.
    """
    row = _get_camera_row(cam_name)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Camera '{cam_name}' not found")

    current_rot = row["rotation"] if "rotation" in row.keys() else 0
    if req.rotation is not None:
        new_rot = (int(req.rotation) % 360)
    else:
        new_rot = (current_rot + (req.step or 90)) % 360

    if new_rot not in (0, 90, 180, 270):
        new_rot = 0

    cam_id = _cam_id_from_name(cam_name)
    set_camera_rotation(cam_id, new_rot)
    return {"ok": True, "cam_id": cam_id, "rotation": new_rot, "name": cam_name}


@router.get("/webcams")
def get_available_webcams_endpoint(
    user: dict = Depends(get_current_user),
):
    """Enumerate available DirectShow host webcams."""
    devices = detect_available_webcams()
    return {"devices": devices}


@router.post("/discover")
def discover_cameras_endpoint(
    user: dict = Depends(require_operator),
):
    """Discover IP cameras and phone webcam apps on local subnet / hotspot."""
    devices = discover_local_cameras(timeout_sec=2.0)
    return {"discovered": devices}


@router.put("/cameras/{cam_name}/zone")
def update_camera_zone(
    cam_name: str,
    body: ZoneUpdate,
    user: dict = Depends(require_operator),
):
    """
    Save or clear the interactive restricted zone polygon for a camera.
    Coordinates must be normalized floats in 0.0-1.0 range relative to the video image.
    Requires at least 3 vertices to save; an empty list clears the zone.
    """
    with get_conn() as conn:
        row = conn.execute(
            "SELECT id FROM cameras WHERE name=?", (cam_name,)
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail=f"Camera '{cam_name}' not found")

        poly = body.polygon or []
        clean_poly = validate_and_clean_polygon(poly) if poly else []
        poly_str = json.dumps(clean_poly) if clean_poly else ""

        conn.execute(
            "UPDATE cameras SET restricted_zone=? WHERE id=?",
            (poly_str, row["id"]),
        )

    cam_id = _cam_id_from_name(cam_name)
    set_camera_zone(cam_id, clean_poly)

    return {
        "message": "Restricted zone saved successfully" if clean_poly else "Restricted zone cleared",
        "cam_name": cam_name,
        "restricted_zone": clean_poly if clean_poly else None,
    }


@router.post("/cameras/{cam_name}/stop")
def stop_monitoring(
    cam_name: str,
    user: dict = Depends(require_operator),
):
    cam_id = _cam_id_from_name(cam_name)
    result = stop_camera(cam_id)
    if not result["ok"]:
        raise HTTPException(status_code=404, detail=result.get("error", "Camera not running"))
    return {"message": f"Monitoring stopped for {cam_name}"}


@router.get("/cameras/{cam_name}/snapshot")
def get_camera_snapshot(
    cam_name: str,
    token: Optional[str] = Query(None),
):
    """
    Return the latest annotated JPEG frame for this camera.
    Accepts token as query param or header so <img src="..."> renders without 401 errors.
    Always returns HTTP 200 with valid JPEG bytes (or styled standby placeholder).
    """
    cam_id = _cam_id_from_name(cam_name)
    jpeg = get_snapshot(cam_id)
    return Response(
        content=jpeg,
        media_type="image/jpeg",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


@router.get("/cameras/{cam_name}/stream")
async def stream_camera(
    cam_name: str,
    token: Optional[str] = Query(None),
):
    """
    Continuous multipart/x-mixed-replace MJPEG video stream directly to an <img> element.
    Provides smooth real-time video playback without client-side polling lag.
    """
    cam_id = _cam_id_from_name(cam_name)

    async def frame_generator():
        while True:
            jpeg = get_snapshot(cam_id)
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
            )
            await asyncio.sleep(0.04)  # ~25 fps smooth streaming rate

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


@router.post("/cameras/{cam_name}/frame")
async def receive_webcam_frame(
    cam_name: str,
    request: Request,
):
    """
    Browser pushes a single JPEG frame from the laptop webcam here.
    Analyzes threats, records evidence, and returns detected events.
    """
    body = await request.body()
    if not body:
        raise HTTPException(status_code=400, detail="Empty frame body")

    with get_conn() as conn:
        row = conn.execute(
            "SELECT id FROM cameras WHERE name=?", (cam_name,)
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Camera not found")

    cam_id = _cam_id_from_name(cam_name)
    events = push_webcam_frame(cam_id, body, row["id"])
    return {"events": events, "frame_received": True}


# ─── WebSocket ──────────────────────────────────────────────────────────────

@router.websocket("/cameras/{cam_name}/ws")
async def camera_websocket(cam_name: str, ws: WebSocket):
    """
    Real-time event stream for a camera.
    Frontend connects here to receive status/detection/heartbeat messages.
    """
    from ..auth import decode_token

    token = ws.query_params.get("token", "")
    if token:
        try:
            decode_token(token)
        except Exception:
            pass  # Non-fatal in local network monitoring

    await ws.accept()
    cam_id = _cam_id_from_name(cam_name)
    q = subscribe(cam_id)
    log.info("WS client connected: cam=%s", cam_name)

    try:
        while True:
            # Drain queue of all ready broadcast messages
            while not q.empty():
                try:
                    msg = q.get_nowait()
                    await ws.send_text(json.dumps(msg))
                except Exception:
                    break

            try:
                data = await asyncio.wait_for(ws.receive_text(), timeout=0.25)
                if data == "ping":
                    await ws.send_text(json.dumps({"type": "pong"}))
            except asyncio.TimeoutError:
                pass
            except WebSocketDisconnect:
                break
    finally:
        unsubscribe(cam_id, q)
        log.info("WS client disconnected: cam=%s", cam_name)
