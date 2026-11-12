"""
WatchNet — Incidents API routes.

GET  /api/incidents            List incidents (filterable)
GET  /api/incidents/{id}       Single incident detail
PATCH /api/incidents/{id}/ack  Acknowledge an incident
GET  /api/incidents/stats      Dashboard statistics
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Header
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional, Any
from pathlib import Path

from ..auth import get_current_user, require_operator, decode_token
from ..config import get_settings
from ..core.sms_service import resolve_critical_incident
from ..database import get_conn

router = APIRouter(tags=["incidents"])


SUPPORTED_THREAT_TYPES = (
    "person_detected",
    "zone_intrusion",
    "fall_detected",
    "fire",
)


@router.get("/stats")
def get_stats(
    scope: str = Query("operational", enum=["operational", "all", "archived"]),
    user: dict = Depends(get_current_user)
):
    """
    Dashboard stats — calculated strictly according to WatchNet operational criteria:
      - Scope 'operational': Valid incidents belonging to the 4 supported categories on operational cameras.
      - Unsupported categories, obsolete upload tests, test fixtures, and false positives are excluded.
      - Scope 'archived' / 'all': For audit view.
    """
    types_in = ",".join(f"'{t}'" for t in SUPPORTED_THREAT_TYPES)
    base_where = f"WHERE is_operational = 1 AND threat_type IN ({types_in})" if scope == "operational" else (
        f"WHERE (is_operational = 0 OR threat_type NOT IN ({types_in}))" if scope == "archived" else ""
    )

    with get_conn() as conn:
        total = conn.execute(f"SELECT COUNT(*) FROM incidents {base_where}").fetchone()[0]
        unack_clause = f"{base_where} AND acknowledged=0" if base_where else "WHERE acknowledged=0"
        unacked = conn.execute(
            f"SELECT COUNT(*) FROM incidents {unack_clause}"
        ).fetchone()[0]

        recent_clause = (
            f"{base_where} AND created_at >= datetime('now', '-24 hours')"
            if base_where else
            "WHERE created_at >= datetime('now', '-24 hours')"
        )
        recent = conn.execute(
            f"SELECT COUNT(*) FROM incidents {recent_clause}"
        ).fetchone()[0]

        # Group by threat type
        by_type_rows = conn.execute(
            f"SELECT threat_type, COUNT(*) as count FROM incidents {base_where} GROUP BY threat_type"
        ).fetchall()
        type_map = {r["threat_type"]: r["count"] for r in by_type_rows}

        # For operational dashboard, guarantee all 4 supported categories exist in the response
        if scope == "operational":
            by_type = {t: type_map.get(t, 0) for t in SUPPORTED_THREAT_TYPES}
        else:
            by_type = type_map

        by_severity = conn.execute(
            f"SELECT severity, COUNT(*) as count FROM incidents {base_where} GROUP BY severity"
        ).fetchall()

        unack_sev_rows = conn.execute(
            f"SELECT severity, COUNT(*) as count FROM incidents {unack_clause} GROUP BY severity"
        ).fetchall()
        unack_sev_map = {r["severity"]: r["count"] for r in unack_sev_rows}

        total_archived = conn.execute(
            f"SELECT COUNT(*) FROM incidents WHERE is_operational = 0 OR threat_type NOT IN ({types_in})"
        ).fetchone()[0]

    return {
        "total_incidents": total,
        "unacknowledged": unacked,
        "last_24h": recent,
        "archived_total": total_archived,
        "by_type": by_type,
        "by_severity": {r["severity"]: r["count"] for r in by_severity},
        "unacknowledged_by_severity": {
            "critical": unack_sev_map.get("critical", 0),
            "high": unack_sev_map.get("high", 0),
            "medium": unack_sev_map.get("medium", 0),
            "low": unack_sev_map.get("low", 0),
        },
    }


@router.get("")
def list_incidents(
    threat_type: Optional[str] = Query(None),
    severity: Optional[str] = Query(None),
    video_id: Optional[int] = Query(None),
    source: Optional[str] = Query(None),
    acknowledged: Optional[bool] = Query(None),
    scope: str = Query("operational", enum=["operational", "archived", "all"]),
    limit: int = Query(100, le=500),
    offset: int = Query(0, ge=0),
    user: dict = Depends(get_current_user),
):
    """
    List incidents with operational filtering.
    Defaults to scope='operational' (showing only valid supported incidents).
    Use scope='archived' to review legacy/test-fixture records.
    """
    clauses = []
    params: list = []

    types_in = ",".join(f"'{t}'" for t in SUPPORTED_THREAT_TYPES)
    if scope == "operational":
        clauses.append(f"i.is_operational = 1 AND i.threat_type IN ({types_in})")
    elif scope == "archived":
        clauses.append(f"(i.is_operational = 0 OR i.threat_type NOT IN ({types_in}))")

    if threat_type:
        clauses.append("i.threat_type = ?")
        params.append(threat_type)
    if severity:
        clauses.append("i.severity = ?")
        params.append(severity)
    if video_id is not None:
        clauses.append("i.video_id = ?")
        params.append(video_id)
    if source:
        clauses.append("i.source = ?")
        params.append(source)
    if acknowledged is not None:
        clauses.append("i.acknowledged = ?")
        params.append(1 if acknowledged else 0)

    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""

    with get_conn() as conn:
        rows = conn.execute(
            f"""SELECT i.*, v.filename AS video_filename, v.test_mode AS video_test_mode
                FROM incidents i
                LEFT JOIN videos v ON v.id = i.video_id
                {where}
                ORDER BY i.created_at DESC
                LIMIT ? OFFSET ?""",
            params + [limit, offset],
        ).fetchall()
        total = conn.execute(
            f"SELECT COUNT(*) FROM incidents i {where}", params
        ).fetchone()[0]

    s = get_settings()
    items = []
    for r in rows:
        d = dict(r)
        items.append(_attach_media_availability(d, s))

    return {
        "total": total,
        "offset": offset,
        "limit": limit,
        "items": items,
    }


def _safe_media_exists(data_dir: Path, rel_path: Optional[str]) -> bool:
    if not rel_path:
        return False
    clean = str(rel_path).replace("\\", "/").lstrip("/")
    if not clean or ".." in Path(clean).parts:
        return False
    try:
        resolved = (data_dir / clean).resolve()
        return resolved.is_relative_to(data_dir.resolve()) and resolved.is_file()
    except Exception:
        return False


def _attach_media_availability(d: dict, s) -> dict:
    d["evidence_exists"] = _safe_media_exists(s.data_dir, d.get("evidence_path"))
    d["raw_evidence_exists"] = _safe_media_exists(s.data_dir, d.get("raw_evidence_path"))
    d["thumbnail_exists"] = _safe_media_exists(s.data_dir, d.get("thumbnail_path"))
    d["video_exists"] = _safe_media_exists(s.data_dir, d.get("video_path"))
    return d


@router.get("/{incident_id}")
def get_incident(incident_id: int, user: dict = Depends(get_current_user)):
    with get_conn() as conn:
        row = conn.execute(
            """SELECT i.*, v.filename AS video_filename, v.test_mode AS video_test_mode
               FROM incidents i
               LEFT JOIN videos v ON v.id = i.video_id
               WHERE i.id=?""",
            (incident_id,)
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Incident not found")
    return _attach_media_availability(dict(row), get_settings())


class AckRequest(BaseModel):
    notes: str = ""


@router.patch("/{incident_id}/ack")
def acknowledge(
    incident_id: int,
    body: AckRequest,
    user: dict = Depends(require_operator),
):
    with get_conn() as conn:
        row = conn.execute(
            "SELECT id FROM incidents WHERE id=?", (incident_id,)
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Incident not found")
        conn.execute(
            "UPDATE incidents SET acknowledged=1, notes=? WHERE id=?",
            (body.notes, incident_id),
        )
    resolve_critical_incident(incident_id, reason="operator_acknowledged")
    return {"message": "Incident acknowledged", "incident_id": incident_id}


def _authenticate_request(
    authorization: Any = Header(None),
    token: Any = Query(None),
) -> dict:
    """Authenticates request via Bearer header or query parameter for media downloads."""
    raw_token = None
    if isinstance(authorization, str) and authorization.startswith("Bearer "):
        raw_token = authorization.split(" ", 1)[1].strip()
    elif isinstance(token, str) and token.strip():
        raw_token = token.strip()

    if not raw_token:
        raise HTTPException(status_code=401, detail="Authentication token required")

    payload = decode_token(raw_token)
    user_id = int(payload["sub"])
    with get_conn() as conn:
        row = conn.execute("SELECT id, name, email, role FROM users WHERE id = ?", (user_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=401, detail="User not found")
    return dict(row)


@router.get("/{incident_id}/evidence/download")
def download_evidence_frame(
    incident_id: int,
    raw: bool = Query(False, description="If true, downloads unannotated raw original frame"),
    authorization: Optional[str] = Header(None),
    token: Optional[str] = Query(None),
):
    """
    Downloads the high-resolution evidence frame (annotated or raw) as an attachment.
    Restricted to authenticated users. Validates filesystem path to prevent traversal.
    """
    _authenticate_request(authorization, token)
    s = get_settings()

    with get_conn() as conn:
        row = conn.execute(
            "SELECT id, evidence_path, raw_evidence_path FROM incidents WHERE id=?",
            (incident_id,)
        ).fetchone()

    if not row:
        raise HTTPException(status_code=404, detail="Incident not found")

    rel_path = row["raw_evidence_path"] if (raw and row["raw_evidence_path"]) else row["evidence_path"]
    if not rel_path:
        raise HTTPException(status_code=404, detail="Evidence frame not available for this incident")

    file_abs = (s.data_dir / rel_path).resolve()
    ev_dir_abs = s.evidence_dir.resolve()

    # Security check: strict subpath validation
    if not str(file_abs).startswith(str(ev_dir_abs)):
        raise HTTPException(status_code=403, detail="Access denied: invalid evidence path")

    if not file_abs.is_file():
        raise HTTPException(status_code=404, detail="Evidence frame file not found on disk")

    download_name = file_abs.name
    return FileResponse(
        path=str(file_abs),
        filename=download_name,
        media_type="image/jpeg",
        headers={"Content-Disposition": f'attachment; filename="{download_name}"'}
    )


@router.get("/{incident_id}/video")
def get_incident_video_stream(
    incident_id: int,
    authorization: Optional[str] = Header(None),
    token: Optional[str] = Query(None),
):
    """
    Streams the recorded video evidence clip for HTML5 video playback.
    Validates user authentication and enforces path containment.
    """
    _authenticate_request(authorization, token)
    s = get_settings()

    with get_conn() as conn:
        row = conn.execute(
            "SELECT id, video_path, video_status FROM incidents WHERE id=?",
            (incident_id,)
        ).fetchone()

    if not row:
        raise HTTPException(status_code=404, detail="Incident not found")

    rel_path = row["video_path"]
    if not rel_path:
        raise HTTPException(
            status_code=404,
            detail=f"Video evidence not available (status: {row['video_status'] or 'none'})"
        )

    file_abs = (s.data_dir / rel_path).resolve()
    ev_dir_abs = s.evidence_dir.resolve()

    if not str(file_abs).startswith(str(ev_dir_abs)):
        raise HTTPException(status_code=403, detail="Access denied: invalid video path")

    if not file_abs.is_file():
        raise HTTPException(status_code=404, detail="Video evidence clip not found on disk")

    media_type = "video/webm" if file_abs.suffix.lower() == ".webm" else "video/mp4"
    return FileResponse(
        path=str(file_abs),
        media_type=media_type,
        headers={"Accept-Ranges": "bytes"}
    )


@router.get("/{incident_id}/video/download")
def download_incident_video(
    incident_id: int,
    authorization: Optional[str] = Header(None),
    token: Optional[str] = Query(None),
):
    """
    Downloads the recorded video clip file as an attachment.
    Restricted to authenticated users.
    """
    _authenticate_request(authorization, token)
    s = get_settings()

    with get_conn() as conn:
        row = conn.execute(
            "SELECT id, video_path, video_status FROM incidents WHERE id=?",
            (incident_id,)
        ).fetchone()

    if not row:
        raise HTTPException(status_code=404, detail="Incident not found")

    rel_path = row["video_path"]
    if not rel_path:
        raise HTTPException(status_code=404, detail="Video clip not available for download")

    file_abs = (s.data_dir / rel_path).resolve()
    ev_dir_abs = s.evidence_dir.resolve()

    if not str(file_abs).startswith(str(ev_dir_abs)):
        raise HTTPException(status_code=403, detail="Access denied: invalid video path")

    if not file_abs.is_file():
        raise HTTPException(status_code=404, detail="Video clip file not found on disk")

    download_name = file_abs.name
    media_type = "video/webm" if file_abs.suffix.lower() == ".webm" else "video/mp4"
    return FileResponse(
        path=str(file_abs),
        filename=download_name,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{download_name}"'}
    )
