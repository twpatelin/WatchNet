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
