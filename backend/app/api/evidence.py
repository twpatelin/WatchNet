"""
WatchNet — Evidence Storage Inspection & Safe Deletion API.

GET  /api/evidence              List active evidence files on disk + storage totals + linked incident metadata
GET  /api/evidence/file         Stream/preview an evidence file safely (supports query token for <img>/<video>)
POST /api/evidence/delete       Safely delete selected evidence files (operators/admins only)
POST /api/evidence/delete-all   Safely delete all active files in evidence/ and thumbnails/ (operators/admins only)

Security guarantees:
  - Strictly resolves relative paths within `data/evidence` and `data/thumbnails`.
  - Rejects path traversal (`..`), absolute paths, `.gitkeep`, DB files, model weights, or app code.
  - Preserves all SQLite `incidents` records when evidence files are deleted.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel

from ..auth import get_current_user, require_operator, decode_token
from ..config import get_settings
from ..database import get_conn

log = logging.getLogger("watchnet.api.evidence")
router = APIRouter(tags=["evidence"])

_ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
_ALLOWED_VIDEO_EXTS = {".mp4", ".webm", ".avi", ".mov"}
_ALLOWED_MEDIA_EXTS = _ALLOWED_IMAGE_EXTS | _ALLOWED_VIDEO_EXTS

_THREAT_LABELS = {
    "fire": "Fire Detected",
    "fall_detected": "Person Fall Detected",
    "zone_intrusion": "Restricted Area Entry",
    "person_detected": "Person Detected",
}


def _resolve_safe_media_path(rel_path: str) -> Path:
    """
    Validates that `rel_path` resolves strictly inside `settings.evidence_dir`
    or `settings.thumbnails_dir` and refers only to an allowed media file.
    """
    s = get_settings()
    clean = (rel_path or "").replace("\\", "/").lstrip("/")
    if not clean or ".." in Path(clean).parts:
        raise HTTPException(status_code=403, detail="Access denied: invalid evidence path")

    target = (s.data_dir / clean).resolve()
    ev_root = s.evidence_dir.resolve()
    th_root = s.thumbnails_dir.resolve()

    if not (target.is_relative_to(ev_root) or target.is_relative_to(th_root)):
        raise HTTPException(status_code=403, detail="Access denied: path outside evidence directories")

    if target.name == ".gitkeep" or target.suffix.lower() not in _ALLOWED_MEDIA_EXTS:
        raise HTTPException(status_code=403, detail="Access denied: only evidence media files can be accessed or deleted")

    return target


def _auth_media(
    authorization: Optional[str] = Header(None),
    token: Optional[str] = Query(None),
) -> dict:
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
        row = conn.execute("SELECT id, name, email, role FROM users WHERE id=?", (user_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=401, detail="User not found")
    return dict(row)


def _incident_index_map() -> dict[str, dict]:
    """Maps normalized relative evidence/raw/video paths to their incident record."""
    mapping: dict[str, dict] = {}
    with get_conn() as conn:
        rows = conn.execute(
            """SELECT id, camera_name, threat_type, severity, confidence,
                      evidence_path, raw_evidence_path, thumbnail_path, video_path,
                      video_duration_sec, source, is_operational, acknowledged, created_at
               FROM incidents
               ORDER BY id DESC"""
        ).fetchall()
    for r in rows:
        d = dict(r)
        for col in ("evidence_path", "raw_evidence_path", "video_path"):
            p = (d.get(col) or "").replace("\\", "/").lstrip("/")
            if p and p not in mapping:
                mapping[p] = d
    return mapping


def _compute_storage_summary() -> dict:
    s = get_settings()
    ev_files = [
        p for p in s.evidence_dir.rglob("*")
        if p.is_file() and p.name != ".gitkeep" and p.suffix.lower() in _ALLOWED_MEDIA_EXTS
    ] if s.evidence_dir.is_dir() else []
    th_files = [
        p for p in s.thumbnails_dir.rglob("*")
        if p.is_file() and p.name != ".gitkeep" and p.suffix.lower() in _ALLOWED_MEDIA_EXTS
    ] if s.thumbnails_dir.is_dir() else []

    ev_bytes = sum(p.stat().st_size for p in ev_files)
    th_bytes = sum(p.stat().st_size for p in th_files)
    total_bytes = ev_bytes + th_bytes
    img_files = [p for p in ev_files if p.suffix.lower() in _ALLOWED_IMAGE_EXTS]
    vid_files = [p for p in ev_files if p.suffix.lower() in _ALLOWED_VIDEO_EXTS]

    return {
        "evidence_files": len(ev_files),
        "image_files": len(img_files),
        "video_files": len(vid_files),
        "thumbnail_files": len(th_files),
        "total_files": len(ev_files) + len(th_files),
        "evidence_bytes": ev_bytes,
        "thumbnail_bytes": th_bytes,
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "evidence_mb": round(ev_bytes / (1024 * 1024), 2),
    }


@router.get("")
def list_evidence_files(
    media_type: Optional[str] = Query(None, enum=["image", "video"]),
    include_raw: bool = Query(False),
    limit: int = Query(300, ge=1, le=1000),
    user: dict = Depends(get_current_user),
):
    """
    Lists active evidence files currently on disk in `data/evidence/`
    paired with related incident metadata and current storage usage.
    """
    s = get_settings()
    inc_map = _incident_index_map()
    storage = _compute_storage_summary()

    items: list[dict] = []
    if s.evidence_dir.is_dir():
        candidates = [
            p for p in s.evidence_dir.rglob("*")
            if p.is_file() and p.name != ".gitkeep" and p.suffix.lower() in _ALLOWED_MEDIA_EXTS
        ]
        # Newest modified first
        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)

        for p in candidates:
            rel = str(p.relative_to(s.data_dir)).replace("\\", "/")
            is_raw = rel.startswith("evidence/raw/")
            if is_raw and not include_raw:
                continue

            ext = p.suffix.lower()
            m_type = "video" if ext in _ALLOWED_VIDEO_EXTS else "image"
            if media_type and m_type != media_type:
                continue

            stat = p.stat()
            inc = inc_map.get(rel)
            thumb_rel = None
            if inc and inc.get("thumbnail_path"):
                th_cand = (s.data_dir / inc["thumbnail_path"]).resolve()
                if th_cand.is_file():
                    thumb_rel = inc["thumbnail_path"].replace("\\", "/")

            threat_type = inc["threat_type"] if inc else ""
            items.append({
                "rel_path": rel,
                "filename": p.name,
                "media_type": m_type,
                "variant": "raw" if is_raw else ("video" if m_type == "video" else "annotated"),
                "size_bytes": stat.st_size,
                "size_kb": round(stat.st_size / 1024, 1),
                "modified_at": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
                "thumbnail_path": thumb_rel,
                "incident_id": inc["id"] if inc else None,
                "camera_name": (inc["camera_name"] if inc else "") or "Unknown Camera",
                "threat_type": threat_type or "unlinked",
                "threat_label": _THREAT_LABELS.get(threat_type, threat_type.replace("_", " ").title() if threat_type else "Saved Snapshot"),
                "severity": inc["severity"] if inc else "low",
                "confidence": inc["confidence"] if inc else None,
                "created_at": inc["created_at"] if inc else datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
            })
            if len(items) >= limit:
                break

    with get_conn() as conn:
        incidents_total = conn.execute("SELECT COUNT(*) FROM incidents").fetchone()[0]

    return {
        "items": items,
        "storage": storage,
        "incidents_preserved": incidents_total,
    }


@router.get("/file")
def get_evidence_file(
    path: str = Query(..., description="Relative evidence path under data/"),
    authorization: Optional[str] = Header(None),
    token: Optional[str] = Query(None),
):
    _auth_media(authorization, token)
    target = _resolve_safe_media_path(path)
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Evidence file no longer available")

    ext = target.suffix.lower()
    if ext == ".mp4":
        media_type = "video/mp4"
    elif ext == ".webm":
        media_type = "video/webm"
    elif ext == ".png":
        media_type = "image/png"
    elif ext == ".webp":
        media_type = "image/webp"
    else:
        media_type = "image/jpeg"

    return FileResponse(path=str(target), media_type=media_type, headers={"Accept-Ranges": "bytes"})


class DeleteEvidenceRequest(BaseModel):
    paths: list[str]


@router.post("/delete")
def delete_selected_evidence(
    req: DeleteEvidenceRequest,
    user: dict = Depends(require_operator),
):
    """
    Deletes only the explicitly selected validated evidence media files.
    Preserves all SQLite incident records and never deletes application/DB/model files.
    """
    if not req.paths:
        raise HTTPException(status_code=400, detail="No evidence paths provided")

    seen: set[str] = set()
    resolved_targets: list[Path] = []
    for raw_rel in req.paths:
        target = _resolve_safe_media_path(raw_rel)
        key = str(target)
        if key not in seen:
            seen.add(key)
            resolved_targets.append(target)

    deleted_count = 0
    freed_bytes = 0
    missing_count = 0

    for target in resolved_targets:
        if target.is_file():
            sz = target.stat().st_size
            target.unlink()
            deleted_count += 1
            freed_bytes += sz
        else:
            missing_count += 1

    log.info(
        "[EVIDENCE] User %s deleted %d evidence file(s), freed %.2f MB (missing=%d)",
        user.get("email"), deleted_count, freed_bytes / (1024 * 1024), missing_count,
    )
    return {
        "ok": True,
        "deleted_count": deleted_count,
        "freed_bytes": freed_bytes,
        "freed_mb": round(freed_bytes / (1024 * 1024), 2),
        "missing_count": missing_count,
        "storage": _compute_storage_summary(),
    }


@router.post("/delete-all")
def delete_all_evidence(user: dict = Depends(require_operator)):
    """
    Deletes all active media files inside `data/evidence/` and `data/thumbnails/`
    while strictly preserving `.gitkeep`, folder structure, `watchnet.db`, incidents,
    camera configs, models, and application code.
    """
    s = get_settings()
    deleted_count = 0
    freed_bytes = 0

    for base in (s.evidence_dir, s.thumbnails_dir):
        if not base.is_dir():
            continue
        for p in list(base.rglob("*")):
            if p.is_file() and p.name != ".gitkeep" and p.suffix.lower() in _ALLOWED_MEDIA_EXTS:
                # Extra path containment check
                res = p.resolve()
                if res.is_relative_to(base.resolve()):
                    sz = res.stat().st_size
                    res.unlink()
                    deleted_count += 1
                    freed_bytes += sz

    log.info(
        "[EVIDENCE] User %s executed Delete All Evidence: removed %d file(s), freed %.2f MB",
        user.get("email"), deleted_count, freed_bytes / (1024 * 1024),
    )
    return {
        "ok": True,
        "deleted_count": deleted_count,
        "freed_bytes": freed_bytes,
        "freed_mb": round(freed_bytes / (1024 * 1024), 2),
        "storage": _compute_storage_summary(),
    }
