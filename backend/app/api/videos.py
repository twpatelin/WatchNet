"""
WatchNet — Video management API routes.

POST /api/videos/upload       Upload a video file
GET  /api/videos              List all videos
GET  /api/videos/{id}         Get single video details
POST /api/videos/{id}/process Re-process a video
DELETE /api/videos/{id}       Delete a video
"""
from __future__ import annotations

import asyncio
import logging
import shutil
import threading
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from typing import Optional

from ..auth import get_current_user, require_operator
from ..config import get_settings
from ..database import get_conn
from ..core.pipeline import process_video

log = logging.getLogger("watchnet.api.videos")
router = APIRouter(tags=["videos"])

ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv"}
MAX_UPLOAD_MB = 500


def _safe_filename(original: str) -> str:
    """Create a unique, safe filename preserving the extension."""
    suffix = Path(original).suffix.lower()
    return f"{uuid.uuid4().hex}{suffix}"


def _run_pipeline_bg(video_id: int, video_path: Path, test_mode: Optional[str] = None) -> None:
    """Run the detection pipeline in a background thread."""
    try:
        process_video(video_id, video_path, test_mode=test_mode)
    except Exception as e:
        log.error("Background pipeline failed for video %d: %s", video_id, e)


@router.post("/upload", status_code=status.HTTP_201_CREATED)
async def upload_video(
    file: UploadFile = File(...),
    camera_name: str = Form(default="Main Camera"),
    location: str = Form(default=""),
    test_mode: str = Form(default="all"),
    auto_process: bool = Form(default=True),
    user: dict = Depends(get_current_user),
):
    """
    Upload a video file for processing.
    The file is saved, a DB record is created, and processing starts in the background.
    """
    s = get_settings()

    # Validate test_mode
    valid_modes = {"all", "fall_detected", "zone_intrusion", "fire"}
    norm_test_mode = test_mode.lower().strip()
    if norm_test_mode not in valid_modes:
        norm_test_mode = "all"

    # Validate extension
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type '{suffix}'. Allowed: {', '.join(ALLOWED_EXTENSIONS)}",
        )

    # Save file
    safe_name = _safe_filename(file.filename or "video")
    dest_path = s.uploads_dir / safe_name
    s.uploads_dir.mkdir(parents=True, exist_ok=True)

    total_bytes = 0
    with open(dest_path, "wb") as f:
        while chunk := await file.read(1024 * 1024):  # 1 MB chunks
            total_bytes += len(chunk)
            if total_bytes > MAX_UPLOAD_MB * 1024 * 1024:
                dest_path.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=f"File exceeds {MAX_UPLOAD_MB} MB limit",
                )
            f.write(chunk)

    # Ensure camera exists
    with get_conn() as conn:
        cam = conn.execute(
            "SELECT id FROM cameras WHERE name=?", (camera_name,)
        ).fetchone()
        if cam is None:
            conn.execute(
                "INSERT INTO cameras (name, location, source_type) VALUES (?,?,?)",
                (camera_name, location, "upload"),
            )
            cam_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        else:
            cam_id = cam["id"]

        conn.execute(
            """INSERT INTO videos (camera_id, filename, filepath, status, test_mode, uploaded_by)
               VALUES (?,?,?,?,?,?)""",
            (cam_id, file.filename, str(dest_path), "pending", norm_test_mode, user["id"]),
        )
        video_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]

    log.info("Uploaded video %d (%s, test_mode=%s, %.1f MB)", video_id, file.filename, norm_test_mode, total_bytes / 1e6)

    # Start background processing
    if auto_process:
        threading.Thread(
            target=_run_pipeline_bg,
            args=(video_id, dest_path, norm_test_mode),
            daemon=True,
        ).start()

    return {
        "video_id": video_id,
        "filename": file.filename,
        "size_bytes": total_bytes,
        "test_mode": norm_test_mode,
        "status": "processing" if auto_process else "pending",
        "message": f"Video uploaded (Test Mode: {norm_test_mode}). Processing started in background." if auto_process
                   else "Video uploaded. Call /process to start detection.",
    }


@router.get("")
def list_videos(user: dict = Depends(get_current_user)):
    with get_conn() as conn:
        rows = conn.execute(
            """SELECT v.id, v.filename, v.status, v.duration_sec, v.frame_count, v.test_mode,
                      v.uploaded_at, v.processed_at,
                      c.name AS camera_name, c.location
               FROM videos v
               LEFT JOIN cameras c ON c.id = v.camera_id
               ORDER BY v.uploaded_at DESC"""
        ).fetchall()
    return [dict(r) for r in rows]


@router.get("/{video_id}")
def get_video(video_id: int, user: dict = Depends(get_current_user)):
    with get_conn() as conn:
        row = conn.execute(
            """SELECT v.*, c.name AS camera_name, c.location
               FROM videos v LEFT JOIN cameras c ON c.id=v.camera_id
               WHERE v.id=?""",
            (video_id,),
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Video not found")
    return dict(row)


@router.post("/{video_id}/process")
def process_video_endpoint(
    video_id: int,
    test_mode: Optional[str] = Query(None),
    user: dict = Depends(require_operator),
):
    with get_conn() as conn:
        row = conn.execute(
            "SELECT filepath, status, test_mode FROM videos WHERE id=?", (video_id,)
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Video not found")
    if row["status"] == "processing":
        raise HTTPException(status_code=409, detail="Video is already being processed")

    eff_mode = test_mode or (row["test_mode"] if "test_mode" in row.keys() else "all")
    video_path = Path(row["filepath"])
    threading.Thread(
        target=_run_pipeline_bg,
        args=(video_id, video_path, eff_mode),
        daemon=True,
    ).start()
    return {"message": "Processing started", "video_id": video_id, "test_mode": eff_mode}


@router.delete("/{video_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_video(video_id: int, user: dict = Depends(require_operator)):
    s = get_settings()
    with get_conn() as conn:
        row = conn.execute(
            "SELECT filepath FROM videos WHERE id=?", (video_id,)
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Video not found")
        # Delete associated incidents and evidence
        incidents = conn.execute(
            "SELECT evidence_path, thumbnail_path FROM incidents WHERE video_id=?",
            (video_id,),
        ).fetchall()
        for inc in incidents:
            for rel_path in (inc["evidence_path"], inc["thumbnail_path"]):
                if rel_path:
                    (s.data_dir / rel_path).unlink(missing_ok=True)
        conn.execute("DELETE FROM incidents WHERE video_id=?", (video_id,))
        conn.execute("DELETE FROM videos WHERE id=?", (video_id,))
    # Delete video file
    Path(row["filepath"]).unlink(missing_ok=True)
