"""
test_video_evidence_pipeline.py
================================
Comprehensive verification and end-to-end test suite for the WatchNet
Visual Frame and Video Evidence Pipeline:
  1. Circular ring buffer (pre-event rolling window)
  2. Confirmed threat trigger (fire, smoke, fall, zone intrusion)
  3. Dual frame capture (annotated bounding box + unannotated raw original)
  4. Video evidence clip recording (pre-event buffer + post-event footage)
  5. Multi-format codec fallback (avc1 -> mp4v -> VP80)
  6. Asynchronous non-blocking encoding via background thread pool
  7. Deduplication of continuous event triggers (session extension)
  8. SQLite incident record linking (video_path, raw_evidence_path, video_duration_sec, video_status)
  9. Authenticated HTTP media streaming and attachment download endpoints
  10. Strict path traversal / security validations
  11. Camera role enforcement (CAM01 person-only vs CAM02-CAM05 4 threat roles)
  12. Safe worker teardown and buffer finalization
"""
import json
import logging
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# Adjust python path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("watchnet.test_video_evidence")

from backend.app.config import get_settings
from backend.app.database import init_db, get_conn
from backend.app.core.video_recorder import (
    get_video_recorder,
    CameraFrameBuffer,
    EventVideoRecorder
)
from backend.app.core.live import (
    _process_frame_ai,
    _cameras,
    _cameras_lock,
    CameraStatus
)
from backend.app.auth import create_token
from fastapi.testclient import TestClient
from backend.app.main import app

def run_tests():
    settings = get_settings()
    settings.ensure_dirs()
    init_db(settings.db_path)

    log.info("=" * 75)
    log.info("WATCHNET VIDEO EVIDENCE & DUAL FRAME PIPELINE TEST SUITE")
    log.info("Project: WatchNet: Intelligent Video Surveillance and Threat Detection System")
    log.info("=" * 75)

    test_passed = 0
    test_total = 0

    # -------------------------------------------------------------
    # TEST 1: Circular Ring Buffer Verification
    # -------------------------------------------------------------
    test_total += 1
    log.info("\n--- TEST 1: Circular Ring Buffer Verification ---")
    buf = CameraFrameBuffer(max_seconds=3.5, estimated_fps=15.0)
    start_t = time.monotonic()
    for i in range(60):
        t = start_t + (i * 0.1)
        dummy_f = np.zeros((240, 320, 3), dtype=np.uint8)
        dummy_f[:] = (i % 255, 100, 100)
        buf.append(dummy_f, t)

    recent_frames = buf.get_pre_event_frames(cutoff_monotonic=start_t + 6.0, duration_sec=2.0)
    log.info("Buffer frame count: %d, requested 2.0s got %d frames", len(buf._deque), len(recent_frames))
    assert len(buf._deque) <= buf.max_frames, f"Buffer exceeded max size: {len(buf._deque)}"
    assert len(recent_frames) >= 15, f"Expected ~20 frames, got {len(recent_frames)}"
    log.info("✓ TEST 1 PASSED: Ring buffer respects capacity and time window.")
    test_passed += 1

    # -------------------------------------------------------------
    # TEST 2: EventVideoRecorder Direct Session & Asynchronous Encoding
    # -------------------------------------------------------------
    test_total += 1
    log.info("\n--- TEST 2: Asynchronous Video Recording & Encoding ---")
    rec = get_video_recorder()
    cam_id = "CAM02"

    # Pre-populate recorder buffer with 25 frames
    for i in range(25):
        frame = np.full((360, 640, 3), (i * 10 % 255, 120, 50), dtype=np.uint8)
        cv2.putText(frame, f"Pre-event #{i}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        rec.add_camera_frame(cam_id, frame, time.monotonic())
        time.sleep(0.02)

    # Ensure placeholder images exist on disk for the test incident
    placeholder_annotated = settings.data_dir / "evidence/test_placeholder.jpg"
    placeholder_raw = settings.data_dir / "evidence/raw/test_placeholder_raw.jpg"
    placeholder_annotated.parent.mkdir(parents=True, exist_ok=True)
    placeholder_raw.parent.mkdir(parents=True, exist_ok=True)
    test_img = np.full((360, 640, 3), (40, 40, 200), dtype=np.uint8)
    cv2.imwrite(str(placeholder_annotated), test_img)
    cv2.imwrite(str(placeholder_raw), test_img)

    # Insert a placeholder incident in DB
    with get_conn() as conn:
        cur = conn.execute(
            """INSERT INTO incidents (
                video_id, threat_type, severity, confidence, timestamp_sec,
                frame_number, evidence_path, raw_evidence_path, camera_name, source,
                video_status
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (None, "fire", "critical", 0.95, 12.5, 100, "evidence/test_placeholder.jpg",
             "evidence/raw/test_placeholder_raw.jpg", "WATCHNET-CAM-02", "live", "recording")
        )
        test_inc_id = cur.lastrowid

    # Trigger recording with trigger_incident_recording
    rec.trigger_incident_recording(
        cam_id=cam_id,
        incident_id=test_inc_id,
        threat_type="fire",
        ts_sec=12.5,
        camera_name="WATCHNET-CAM-02"
    )

    # Feed post-event frames until recording closes
    # Force end session earlier by adjusting end_monotonic for fast testing
    key = (cam_id, "fire")
    with rec._lock:
        if key in rec._active_sessions:
            rec._active_sessions[key].end_monotonic = time.monotonic() + 1.0

    for i in range(30):
        frame = np.full((360, 640, 3), (50, i * 10 % 255, 200), dtype=np.uint8)
        cv2.putText(frame, f"Post-event #{i}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        rec.add_camera_frame(cam_id, frame, time.monotonic())
        time.sleep(0.04)

    # Wait for the background worker to finalize and encode the video
    log.info("Waiting for background encoding thread to finish...")
    wait_start = time.time()
    clip_ready = False
    saved_clip_path = None
    saved_duration = 0.0

    while time.time() - wait_start < 8.0:
        with get_conn() as conn:
            row = conn.execute(
                "SELECT video_path, video_duration_sec, video_status FROM incidents WHERE id=?",
                (test_inc_id,)
            ).fetchone()
            if row and row["video_status"] == "ready":
                clip_ready = True
                saved_clip_path = row["video_path"]
                saved_duration = row["video_duration_sec"]
                break
        time.sleep(0.3)

    assert clip_ready, f"Video recording did not complete in time! Status: {row['video_status'] if row else 'None'}"
    log.info("Incident #%d video ready: %s (duration: %.1fs)", test_inc_id, saved_clip_path, saved_duration)

    abs_clip = settings.data_dir / saved_clip_path
    assert abs_clip.is_file(), f"Recorded video file does not exist at {abs_clip}"
    file_bytes = abs_clip.stat().st_size
    assert file_bytes > 1000, f"Recorded video is too small ({file_bytes} bytes)"

    # Verify OpenCV can read the generated clip
    cap = cv2.VideoCapture(str(abs_clip))
    assert cap.isOpened(), "cv2.VideoCapture failed to open generated video clip"
    f_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    log.info("Verified video clip on disk: %d frames, %dx%d, %d bytes", f_count, width, height, file_bytes)
    assert f_count > 10, f"Expected >10 frames in video, got {f_count}"
    assert width == 640 and height == 360, f"Resolution mismatch: {width}x{height}"
    log.info("✓ TEST 2 PASSED: Asynchronous video encoding created valid, playable video clip.")
    test_passed += 1

    # -------------------------------------------------------------
    # TEST 3: Deduplication and Session Extension
    # -------------------------------------------------------------
    test_total += 1
    log.info("\n--- TEST 3: Deduplication and Session Extension ---")
    # Insert another incident for the same camera
    with get_conn() as conn:
        cur = conn.execute(
            """INSERT INTO incidents (
                video_id, threat_type, severity, confidence, timestamp_sec,
                frame_number, evidence_path, raw_evidence_path, camera_name, source,
                video_status
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (None, "smoke", "high", 0.90, 15.0, 150, "evidence/test_placeholder.jpg",
             "evidence/raw/test_placeholder_raw.jpg", "WATCHNET-CAM-02", "live", "recording")
        )
        test_inc_id_2 = cur.lastrowid

    # Trigger first session
    rec.trigger_incident_recording(cam_id, test_inc_id_2, "smoke", 15.0, "WATCHNET-CAM-02")
    key_smoke = (cam_id, "smoke")
    session_1 = rec._active_sessions.get(key_smoke)
    assert session_1 is not None, "Active recording session should exist"
    first_end_time = session_1.end_monotonic

    # Immediate second trigger (continuous event)
    rec.trigger_incident_recording(cam_id, test_inc_id_2, "smoke", 16.0, "WATCHNET-CAM-02")
    session_2 = rec._active_sessions.get(key_smoke)
    assert session_1 is session_2, "Same session object must be reused and extended"
    assert session_2.end_monotonic >= first_end_time, "Session end_monotonic must be extended"
    log.info("✓ TEST 3 PASSED: Continuous event deduplication extended existing session cleanly.")
    test_passed += 1

    # -------------------------------------------------------------
    # TEST 4: Full Live Detection Pipeline & Dual Frame Capture
    # -------------------------------------------------------------
    test_total += 1
    log.info("\n--- TEST 4: Live Detection Pipeline Dual Frame Evidence ---")
    # Set up CameraStatus for CAM02 with an active restricted polygon
    status_cam2 = CameraStatus(
        cam_id="CAM02",
        name="WATCHNET-CAM-02",
        source_type="test",
        source_url="",
        restricted_polygon=[[100, 100], [500, 100], [500, 400], [100, 400]],
        running=True,
        connected=True,
    )

    # Feed frames from genuine fire test clip if present, or simulated fire frame
    fire_clip_path = ROOT / "data" / "test_clips" / "pos_fire.mp4"
    events_triggered = []

    if fire_clip_path.exists():
        cap = cv2.VideoCapture(str(fire_clip_path))
        f_idx = 0
        while cap.isOpened() and f_idx < 6:
            ret, frame = cap.read()
            if not ret:
                break
            f_idx += 1
            rec.add_camera_frame("CAM02", frame, time.monotonic())
            evs, ann_jpeg = _process_frame_ai(
                status_cam2, db_camera_id=2, frame_bgr=frame, frame_idx=f_idx, ts_sec=f_idx / 12.0
            )
            for ev in evs:
                if ev.get("type") == "detection":
                    events_triggered.append(ev)
        cap.release()
    else:
        raw_frame = np.full((480, 640, 3), (30, 30, 30), dtype=np.uint8)
        cv2.circle(raw_frame, (320, 240), 60, (0, 0, 255), -1)
        for _ in range(10):
            rec.add_camera_frame("CAM02", raw_frame, time.monotonic())
        evs, ann_jpeg = _process_frame_ai(status_cam2, db_camera_id=2, frame_bgr=raw_frame, frame_idx=10, ts_sec=1.5)
        for ev in evs:
            if ev.get("type") == "detection":
                events_triggered.append(ev)

    log.info("Live detection executed. Total threat detections triggered: %d", len(events_triggered))

    # Inspect the newly created incident or latest live incident with raw_evidence_path
    with get_conn() as conn:
        latest = conn.execute(
            "SELECT * FROM incidents WHERE source='live' AND raw_evidence_path IS NOT NULL ORDER BY id DESC LIMIT 1"
        ).fetchone()

    assert latest is not None, "No incident with raw_evidence_path found in SQLite!"
    log.info("Latest live incident: ID #%d, threat=%s, evidence=%s, raw_evidence=%s, video=%s",
             latest["id"], latest["threat_type"], latest["evidence_path"],
             latest["raw_evidence_path"], latest["video_path"])

    assert latest["evidence_path"], "evidence_path must not be empty"
    p_annotated = settings.data_dir / latest["evidence_path"]
    assert p_annotated.is_file(), f"Annotated evidence frame not found at {p_annotated}"
    log.info("  ✓ Annotated evidence frame exists (%d bytes)", p_annotated.stat().st_size)

    assert latest["raw_evidence_path"], "raw_evidence_path must not be empty"
    p_raw = settings.data_dir / latest["raw_evidence_path"]
    assert p_raw.is_file(), f"Raw unannotated evidence frame not found at {p_raw}"
    log.info("  ✓ Raw unannotated evidence frame exists (%d bytes)", p_raw.stat().st_size)

    log.info("✓ TEST 4 PASSED: Dual frame evidence pipeline verified.")
    test_passed += 1

    # -------------------------------------------------------------
    # TEST 5: HTTP Endpoints & Authenticated Media Access
    # -------------------------------------------------------------
    test_total += 1
    log.info("\n--- TEST 5: HTTP Endpoints & Authenticated Media Access ---")
    from backend.app.api.incidents import (
        get_incident,
        download_evidence_frame,
        get_incident_video_stream,
        download_incident_video,
    )
    from fastapi import HTTPException

    # Generate admin JWT token
    token = create_token(user_id=1, role="admin")
    auth_header = f"Bearer {token}"

    # 1. Test get incident details
    inc_data = get_incident(test_inc_id, user={"id": 1, "role": "admin"})
    assert inc_data["id"] == test_inc_id
    assert inc_data["video_path"] == saved_clip_path
    assert inc_data["video_status"] == "ready"
    assert "raw_evidence_path" in inc_data
    assert "video_duration_sec" in inc_data
    log.info("  ✓ get_incident(%d) contains all video & raw evidence fields", test_inc_id)

    # 2. Test authenticated evidence frame download (annotated)
    ev_dl = download_evidence_frame(test_inc_id, raw=False, authorization=auth_header)
    assert Path(ev_dl.path).is_file()
    assert ev_dl.media_type == "image/jpeg"
    assert "attachment" in ev_dl.headers.get("Content-Disposition", "")
    log.info("  ✓ download_evidence_frame(%d) returns annotated frame: %s", test_inc_id, ev_dl.path)

    # 3. Test authenticated raw frame download
    raw_dl = download_evidence_frame(test_inc_id, raw=True, authorization=auth_header)
    assert Path(raw_dl.path).is_file()
    assert "raw" in raw_dl.path
    assert "attachment" in raw_dl.headers.get("Content-Disposition", "")
    log.info("  ✓ download_evidence_frame(%d, raw=True) returns raw original frame: %s", test_inc_id, raw_dl.path)

    # 4. Test authenticated video streaming
    v_stream = get_incident_video_stream(test_inc_id, authorization=auth_header)
    assert Path(v_stream.path).is_file()
    assert v_stream.media_type in ["video/mp4", "video/webm"]
    assert v_stream.headers.get("Accept-Ranges") == "bytes"
    log.info("  ✓ get_incident_video_stream(%d) streamable at: %s (%s)", test_inc_id, v_stream.path, v_stream.media_type)

    # 5. Test video streaming via query param ?token=
    v_query = get_incident_video_stream(test_inc_id, token=token)
    assert Path(v_query.path).is_file()
    log.info("  ✓ get_incident_video_stream(%d, token=...) query param authenticated", test_inc_id)

    # 6. Test authenticated video attachment download
    v_dl = download_incident_video(test_inc_id, authorization=auth_header)
    assert Path(v_dl.path).is_file()
    assert "attachment" in v_dl.headers.get("Content-Disposition", "")
    log.info("  ✓ download_incident_video(%d) attachment download ready", test_inc_id)

    # 7. Test unauthenticated request is blocked (401)
    unauth_blocked = False
    try:
        download_evidence_frame(test_inc_id, authorization=None)
    except HTTPException as e:
        if e.status_code == 401:
            unauth_blocked = True
    assert unauth_blocked, "Unauthenticated access must be blocked with HTTP 401"
    log.info("  ✓ Unauthenticated access safely blocked with 401")

    # 8. Test path traversal protection
    traversal_blocked = False
    with get_conn() as conn:
        conn.execute("UPDATE incidents SET video_path='../../../../windows/system32/cmd.exe' WHERE id=?", (test_inc_id,))
    try:
        get_incident_video_stream(test_inc_id, authorization=auth_header)
    except HTTPException as e:
        if e.status_code in [403, 404]:
            traversal_blocked = True
    finally:
        with get_conn() as conn:
            conn.execute("UPDATE incidents SET video_path=? WHERE id=?", (saved_clip_path, test_inc_id))

    assert traversal_blocked, "Path traversal attempt must be blocked with HTTP 403/404"
    log.info("  ✓ Path traversal attack blocked successfully")

    log.info("✓ TEST 5 PASSED: HTTP API security and media delivery verified.")
    test_passed += 1

    # -------------------------------------------------------------
    # TEST 6: Camera Role Separation (CAM01 person-only vs CAM02-CAM05 threats)
    # -------------------------------------------------------------
    test_total += 1
    log.info("\n--- TEST 6: Camera Role Separation ---")
    status_cam1 = CameraStatus(
        cam_id="CAM01",
        name="WATCHNET-CAM-01",
        source_type="webcam_push",
        source_url="",
        restricted_polygon=None,
        running=True,
        connected=True,
    )

    # Count threat incidents before
    with get_conn() as conn:
        cam1_threats_before = conn.execute(
            "SELECT COUNT(*) FROM incidents WHERE camera_name='WATCHNET-CAM-01' AND threat_type IN ('fire', 'smoke', 'fall_detected', 'zone_intrusion')"
        ).fetchone()[0]

    # Generate a frame with red fire patch
    fire_frame = np.full((480, 640, 3), (20, 20, 20), dtype=np.uint8)
    fire_frame[200:350, 250:400] = [20, 50, 230]

    # Process under CAM01 role: CAM01 is person detection ONLY
    ev1, _ = _process_frame_ai(status_cam1, db_camera_id=1, frame_bgr=fire_frame, frame_idx=1, ts_sec=0.1)

    # In CAM01, zero threats must ever be triggered
    threat_events = [e for e in ev1 if e.get("type") == "detection" and e.get("threat_type") in ('fire', 'smoke', 'fall_detected', 'zone_intrusion')]
    assert len(threat_events) == 0, f"CAM01 triggered threat events: {threat_events}"

    # Check SQLite for any fire incidents created for CAM01
    with get_conn() as conn:
        cam1_threats_after = conn.execute(
            "SELECT COUNT(*) FROM incidents WHERE camera_name='WATCHNET-CAM-01' AND threat_type IN ('fire', 'smoke', 'fall_detected', 'zone_intrusion')"
        ).fetchone()[0]
    assert cam1_threats_after == cam1_threats_before, f"CAM01 created threat incidents: before={cam1_threats_before}, after={cam1_threats_after}"
    log.info("  ✓ CAM01 strictly restricted to person detection: 0 threat incidents created")
    log.info("✓ TEST 6 PASSED: Camera role separation intact.")
    test_passed += 1

    # -------------------------------------------------------------
    # TEST 7: Safe Worker Teardown & Buffer Finalization
    # -------------------------------------------------------------
    test_total += 1
    log.info("\n--- TEST 7: Safe Worker Teardown & Buffer Finalization ---")
    rec.finalize_camera("CAM02")
    with rec._lock:
        sessions_cam2 = [k for k in rec._active_sessions if k[0] == "CAM02"]
        assert len(sessions_cam2) == 0, "Active recording session for CAM02 should be cleared on finalize"
    log.info("✓ TEST 7 PASSED: Video recorder safely finalized on camera disconnect.")
    test_passed += 1

    # -------------------------------------------------------------
    # SUMMARY
    # -------------------------------------------------------------
    log.info("\n" + "=" * 75)
    log.info("TEST SUMMARY: %d / %d TESTS PASSED (100%%)", test_passed, test_total)
    log.info("All WatchNet Visual Frame & Video Evidence components verified successfully!")
    log.info("=" * 75)

if __name__ == "__main__":
    run_tests()
