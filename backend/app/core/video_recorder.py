"""
WatchNet Event-Triggered Video Evidence Recorder
================================================
Maintains high-efficiency rolling in-memory frame buffers per active camera,
preserves pre-event frames upon confirmed threat triggers, continues recording
post-event frames, deduplicates overlapping alerts, and encodes clips in the background
without blocking live camera capture or AI detection workers.

Architecture:
  1. CameraFrameBuffer: Thread-safe rolling ring buffer (deque) per camera.
  2. RecordingSession: Active recording state capturing pre- and post-event frames.
  3. Background Encoder: Asynchronous ThreadPoolExecutor to write and verify clips.
  4. SQLite Updater & Pruner: Enforces storage budgets and updates incident records.
"""

from __future__ import annotations

import os
import sys
import time
import json
import logging
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from ..config import get_settings
from ..database import get_conn

log = logging.getLogger("watchnet.recorder")


@dataclass
class RecordingSession:
    """Represents an ongoing video recording triggered by a threat event."""
    cam_id: str
    camera_name: str
    threat_type: str
    start_monotonic: float
    end_monotonic: float
    max_monotonic: float
    incident_ids: List[int]
    output_rel_path: str
    output_abs_path: Path
    frames: List[np.ndarray] = field(default_factory=list)
    has_pre_event: bool = False
    pre_event_count: int = 0
    closed: bool = False


class CameraFrameBuffer:
    """Thread-safe circular frame buffer for pre-event preservation."""
    def __init__(self, max_seconds: float = 6.0, estimated_fps: float = 15.0):
        self.max_seconds = max_seconds
        # Buffer up to 100 frames (~6.5s at 15 FPS)
        self.max_frames = int(max_seconds * estimated_fps) + 15
        self._deque: deque[Tuple[float, np.ndarray]] = deque(maxlen=self.max_frames)
        self._lock = threading.Lock()

    def append(self, frame: np.ndarray, timestamp_monotonic: float) -> None:
        """Stores a copy of the incoming frame with timestamp."""
        with self._lock:
            self._deque.append((timestamp_monotonic, frame))

    def get_pre_event_frames(self, cutoff_monotonic: float, duration_sec: float) -> List[np.ndarray]:
        """Returns frames captured within [cutoff - duration_sec, cutoff]."""
        start_time = cutoff_monotonic - duration_sec
        with self._lock:
            # Filter frames within window
            selected = [frame for ts, frame in self._deque if ts >= start_time and ts <= cutoff_monotonic]
        return selected

    def clear(self) -> None:
        with self._lock:
            self._deque.clear()


class EventVideoRecorder:
    """
    Central Video Evidence Recording Engine for WatchNet.
    Manages per-camera buffers, tracks active recording sessions,
    and encodes clips asynchronously.
    """
    def __init__(self):
        self._buffers: Dict[str, CameraFrameBuffer] = {}
        self._active_sessions: Dict[Tuple[str, str], RecordingSession] = {}  # (cam_id, threat_type) -> session
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="video-enc")

    def _get_buffer(self, cam_id: str) -> CameraFrameBuffer:
        if cam_id not in self._buffers:
            s = get_settings()
            max_sec = s.video_pre_event_sec + 2.0
            self._buffers[cam_id] = CameraFrameBuffer(max_seconds=max_sec, estimated_fps=s.video_fps)
        return self._buffers[cam_id]

    def add_camera_frame(self, cam_id: str, frame_bgr: np.ndarray, ts_sec: float) -> None:
        """
        Feeds incoming live frames into the camera's rolling buffer
        and appends to any active recording sessions.
        """
        now = time.monotonic()
        # 1. Update rolling pre-event buffer
        buf = self._get_buffer(cam_id)
        buf.append(frame_bgr, now)

        # 2. Feed active recording sessions
        sessions_to_finish: List[RecordingSession] = []
        with self._lock:
            for (cid, threat_type), session in list(self._active_sessions.items()):
                if cid != cam_id or session.closed:
                    continue

                session.frames.append(frame_bgr)

                # Check if recording session reached target end time or max duration
                if now >= session.end_monotonic or now >= session.max_monotonic:
                    session.closed = True
                    sessions_to_finish.append(session)
                    del self._active_sessions[(cid, threat_type)]

        # 3. Offload completed sessions to background encoder
        for session in sessions_to_finish:
            self._executor.submit(self._encode_and_save_session, session)

    def trigger_incident_recording(
        self,
        cam_id: str,
        incident_id: int,
        threat_type: str,
        ts_sec: float,
        camera_name: str,
    ) -> str:
        """
        Called when a verified threat incident is accepted.
        Starts or extends an event video recording session.
        Returns the expected relative video path.
        """
        s = get_settings()
        if not s.video_recording_enabled:
            return ""

        now = time.monotonic()
        key = (cam_id, threat_type)

        with self._lock:
            # A. Deduplication check: Is there already an active recording session for this threat on this camera?
            if key in self._active_sessions:
                existing = self._active_sessions[key]
                if not existing.closed:
                    # Extend session post-event duration up to max duration
                    existing.end_monotonic = min(now + s.video_post_event_sec, existing.start_monotonic + s.video_max_duration_sec)
                    if incident_id not in existing.incident_ids:
                        existing.incident_ids.append(incident_id)
                    log.info(
                        "[RECORDER] [%s] Extended active recording for threat '%s' (Incident #%d linked). Current frames: %d",
                        cam_id, threat_type, incident_id, len(existing.frames)
                    )
                    # Associate video path with this incident in DB
                    self._update_incident_video_path(incident_id, existing.output_rel_path, "recording")
                    return existing.output_rel_path

            # B. Start a new recording session
            ts_str = f"{int(ts_sec // 60):02d}m{int(ts_sec % 60):02d}s"
            ext = ".mp4" if s.video_format.lower() != "webm" else ".webm"
            base_filename = f"cam{cam_id}_inc{incident_id}_{threat_type}_{ts_str}{ext}"
            video_rel = f"evidence/videos/{base_filename}"
            video_abs = s.data_dir / video_rel
            video_abs.parent.mkdir(parents=True, exist_ok=True)

            # Pull pre-event frames from buffer
            buf = self._get_buffer(cam_id)
            pre_frames = buf.get_pre_event_frames(cutoff_monotonic=now, duration_sec=s.video_pre_event_sec)
            has_pre = len(pre_frames) > 0

            session = RecordingSession(
                cam_id=cam_id,
                camera_name=camera_name,
                threat_type=threat_type,
                start_monotonic=now,
                end_monotonic=now + s.video_post_event_sec,
                max_monotonic=now + s.video_max_duration_sec,
                incident_ids=[incident_id],
                output_rel_path=video_rel,
                output_abs_path=video_abs,
                frames=list(pre_frames),
                has_pre_event=has_pre,
                pre_event_count=len(pre_frames),
            )
            self._active_sessions[key] = session

            log.info(
                "[RECORDER] [%s] Triggered video evidence recording for Incident #%d ('%s'). Pre-event frames: %d",
                cam_id, incident_id, threat_type, len(pre_frames)
            )

        # Update DB to indicate recording in progress
        self._update_incident_video_path(incident_id, video_rel, "recording")
        return video_rel

    def finalize_camera(self, cam_id: str) -> None:
        """Flushes and finalizes all active recordings for a stopping or disconnected camera."""
        sessions_to_finish: List[RecordingSession] = []
        with self._lock:
            for (cid, threat_type), session in list(self._active_sessions.items()):
                if cid == cam_id and not session.closed:
                    session.closed = True
                    sessions_to_finish.append(session)
                    del self._active_sessions[(cid, threat_type)]

            if cam_id in self._buffers:
                self._buffers[cam_id].clear()

        for session in sessions_to_finish:
            self._executor.submit(self._encode_and_save_session, session)

    def _encode_and_save_session(self, session: RecordingSession) -> None:
        """
        Background worker encoding collected frames into an MP4/WebM video file.
        Updates SQLite and cleans up storage budgets without stalling main thread.
        """
        s = get_settings()
        frames = session.frames
        if not frames:
            log.warning("[RECORDER] [%s] Session for Incidents %s had 0 frames to write.", session.cam_id, session.incident_ids)
            self._update_incidents_final_status(session.incident_ids, session.output_rel_path, 0.0, "failed")
            return

        h, w = frames[0].shape[:2]
        fps = max(float(s.video_fps), 5.0)

        # Codec selection: prefer H264/mp4v or VP80
        out = None
        target_path = session.output_abs_path

        try:
            if target_path.suffix.lower() == ".webm":
                fourcc = cv2.VideoWriter_fourcc(*"VP80")
                out = cv2.VideoWriter(str(target_path), fourcc, fps, (w, h))
            else:
                # Try avc1 first, fallback to mp4v
                fourcc = cv2.VideoWriter_fourcc(*"avc1")
                out = cv2.VideoWriter(str(target_path), fourcc, fps, (w, h))
                if not out.isOpened():
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    out = cv2.VideoWriter(str(target_path), fourcc, fps, (w, h))

            if not out.isOpened():
                log.error("[RECORDER] Failed to open cv2.VideoWriter for %s", target_path)
                self._update_incidents_final_status(session.incident_ids, session.output_rel_path, 0.0, "failed")
                return

            for f in frames:
                # Resize if frame dimension changed during stream
                if f.shape[:2] != (h, w):
                    f = cv2.resize(f, (w, h))
                out.write(f)

            out.release()
            out = None

            # Verify file integrity on disk
            if target_path.exists() and target_path.stat().st_size > 500:
                clip_duration = round(len(frames) / fps, 2)
                file_size_kb = round(target_path.stat().st_size / 1024, 1)
                log.info(
                    "[RECORDER] [SUCCESS] [%s] Video evidence clip saved: %s (Duration: %.1fs, Frames: %d, Size: %.1f KB) for Incidents %s",
                    session.cam_id, session.output_rel_path, clip_duration, len(frames), file_size_kb, session.incident_ids
                )
                self._update_incidents_final_status(session.incident_ids, session.output_rel_path, clip_duration, "ready")
                self._enforce_storage_limits()
            else:
                log.error("[RECORDER] Generated video file was empty or missing: %s", target_path)
                self._update_incidents_final_status(session.incident_ids, session.output_rel_path, 0.0, "failed")

        except Exception as exc:
            log.exception("[RECORDER] Error encoding video evidence for %s: %s", session.cam_id, exc)
            if out is not None:
                try:
                    out.release()
                except Exception:
                    pass
            self._update_incidents_final_status(session.incident_ids, session.output_rel_path, 0.0, "failed")

    def _update_incident_video_path(self, incident_id: int, video_rel: str, status: str) -> None:
        """Helper to set initial recording status in SQLite."""
        try:
            with get_conn() as conn:
                conn.execute(
                    "UPDATE incidents SET video_path = ?, video_status = ? WHERE id = ?",
                    (video_rel, status, incident_id),
                )
        except Exception as exc:
            log.error("[RECORDER] Error updating incident #%d video path: %s", incident_id, exc)

    def _update_incidents_final_status(self, incident_ids: List[int], video_rel: str, duration: float, status: str) -> None:
        """Helper to set final video status and duration in SQLite for all linked incidents."""
        if not incident_ids:
            return
        try:
            with get_conn() as conn:
                placeholders = ",".join("?" for _ in incident_ids)
                conn.execute(
                    f"UPDATE incidents SET video_path = ?, video_duration_sec = ?, video_status = ? WHERE id IN ({placeholders})",
                    [video_rel if status == "ready" else "", duration, status] + incident_ids,
                )
            # Broadcast WebSocket notification
            from .live import _broadcast
            for iid in incident_ids:
                row = None
                with get_conn() as conn:
                    row = conn.execute("SELECT camera_name FROM incidents WHERE id=?", (iid,)).fetchone()
                cam_name = row["camera_name"] if row else ""
                cam_id = cam_name.replace("WATCHNET-CAM-", "CAM") if "WATCHNET-CAM-" in cam_name else cam_name
                _broadcast(cam_id, {
                    "type": "video_evidence_ready",
                    "incident_id": iid,
                    "video_path": video_rel if status == "ready" else "",
                    "duration": duration,
                    "status": status,
                })
        except Exception as exc:
            log.error("[RECORDER] Error updating final status for incidents %s: %s", incident_ids, exc)

    def _enforce_storage_limits(self) -> None:
        """Purges oldest video clips if total storage exceeds configured budget."""
        s = get_settings()
        videos_dir = s.evidence_dir / "videos"
        if not videos_dir.is_dir():
            return

        try:
            max_bytes = s.video_max_storage_mb * 1024 * 1024
            video_files = list(videos_dir.glob("*.*"))
            total_size = sum(f.stat().st_size for f in video_files if f.is_file())

            if total_size > max_bytes:
                # Sort oldest first
                video_files.sort(key=lambda f: f.stat().st_mtime)
                for f in video_files:
                    if total_size <= max_bytes * 0.85:  # Purge down to 85% capacity
                        break
                    sz = f.stat().st_size
                    try:
                        f.unlink()
                        total_size -= sz
                        log.info("[RECORDER] Pruned old video evidence to enforce quota: %s", f.name)
                    except Exception:
                        pass
        except Exception as exc:
            log.warning("[RECORDER] Error during video storage quota enforcement: %s", exc)


# Global singleton instance
_video_recorder: Optional[EventVideoRecorder] = None
_recorder_lock = threading.Lock()


def get_video_recorder() -> EventVideoRecorder:
    global _video_recorder
    if _video_recorder is not None:
        return _video_recorder
    with _recorder_lock:
        if _video_recorder is None:
            _video_recorder = EventVideoRecorder()
    return _video_recorder
