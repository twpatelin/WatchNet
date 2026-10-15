"""
WatchNet — Incidents API routes.

GET  /api/incidents            List incidents (filterable)
GET  /api/incidents/{id}       Single incident detail
PATCH /api/incidents/{id}/ack  Acknowledge an incident
GET  /api/incidents/stats      Dashboard statistics
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from typing import Optional

from ..auth import get_current_user, require_operator
from ..database import get_conn

router = APIRouter(tags=["incidents"])


@router.get("/stats")
def get_stats(user: dict = Depends(get_current_user)):
    """Dashboard stats — total incidents, by type, by severity, last 24h."""
    with get_conn() as conn:
        total = conn.execute("SELECT COUNT(*) FROM incidents").fetchone()[0]
        unacked = conn.execute(
            "SELECT COUNT(*) FROM incidents WHERE acknowledged=0"
        ).fetchone()[0]
        by_type = conn.execute(
            "SELECT threat_type, COUNT(*) as count FROM incidents GROUP BY threat_type ORDER BY count DESC"
        ).fetchall()
        by_severity = conn.execute(
            "SELECT severity, COUNT(*) as count FROM incidents GROUP BY severity"
        ).fetchall()
        recent = conn.execute(
            """SELECT COUNT(*) FROM incidents
               WHERE created_at >= datetime('now', '-24 hours')"""
        ).fetchone()[0]
        videos_done = conn.execute(
            "SELECT COUNT(*) FROM videos WHERE status='done'"
        ).fetchone()[0]
        videos_total = conn.execute("SELECT COUNT(*) FROM videos").fetchone()[0]
    return {
        "total_incidents": total,
        "unacknowledged": unacked,
        "last_24h": recent,
        "videos_processed": videos_done,
        "videos_total": videos_total,
        "by_type": {r["threat_type"]: r["count"] for r in by_type},
        "by_severity": {r["severity"]: r["count"] for r in by_severity},
    }


@router.get("")
def list_incidents(
    threat_type: Optional[str] = Query(None),
    severity: Optional[str] = Query(None),
    video_id: Optional[int] = Query(None),
    source: Optional[str] = Query(None),
    acknowledged: Optional[bool] = Query(None),
    limit: int = Query(100, le=500),
    offset: int = Query(0, ge=0),
    user: dict = Depends(get_current_user),
):
    """List incidents with optional filters."""
    clauses = []
    params: list = []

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

    return {
        "total": total,
        "offset": offset,
        "limit": limit,
        "items": [dict(r) for r in rows],
    }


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
    return dict(row)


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
    return {"message": "Incident acknowledged", "incident_id": incident_id}
