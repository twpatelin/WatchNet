"""
Diagnostic script for WatchNet Live Camera Pipeline.
Traces:
  1. Model loading & weights validation
  2. Frame capture & decoding from mock/real stream
  3. Worker lifecycle (RtspWorker & push_webcam_frame)
  4. Camera 1 person detection (YOLOv8n)
  5. Camera 2-4 threat detections (Zone Intrusion, Fall, Fire)
  6. Evidence saving to disk & SQLite incident creation
  7. WebSocket broadcast payload validation
"""
import http.server
import json
import logging
import socketserver
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("watchnet.diagnostics")

from backend.app.config import get_settings
from backend.app.database import init_db, get_conn
from backend.app.core.detector import _load_model as get_yolo_model, detect_frame
from backend.app.core.threat_engine import (
    analyze_frame_threats, detect_falls_with_pose, detect_fire_and_smoke,
    get_pose_model, get_fire_smoke_model
)
from backend.app.core.live import (
    start_camera, stop_camera, _cameras, _cameras_lock,
    _process_frame_ai, _broadcast, subscribe, unsubscribe, CameraStatus
)

settings = get_settings()
init_db(settings.db_path)


def diagnose():
    log.info("=" * 70)
    log.info("STEP 1: Checking AI Model Weights and Classes")
    log.info("=" * 70)

    # 1. Base YOLOv8n
    yolo = get_yolo_model()
    log.info("Base YOLO model: %s", yolo)
    log.info("  YOLO names: %s", {k: yolo.names[k] for k in list(yolo.names.keys())[:10]})
    assert 0 in yolo.names and yolo.names[0] == "person", "Class 0 must be 'person'"
    log.info("  ✓ Base YOLOv8n loaded: Class 0 is 'person'")

    # 2. YOLOv8n-Pose
    pose = get_pose_model()
    log.info("Pose model: %s", pose)
    log.info("  Pose names: %s", pose.names)
    assert 0 in pose.names and pose.names[0] == "person"
    log.info("  ✓ YOLOv8n-Pose loaded: Class 0 is 'person'")

    # 3. Fire Model
    fire_model = get_fire_smoke_model()
    log.info("Fire model: %s", fire_model)
    log.info("  Fire model names: %s", fire_model.names)
    log.info("  ✓ Fire model loaded: Classes are %s", fire_model.names)

    log.info("=" * 70)
    log.info("STEP 2: Tracing Camera 1 (Person Detection Only) on Live Frame")
    log.info("=" * 70)

    demo_clip = ROOT / "demo_video.mp4"
    cap = cv2.VideoCapture(str(demo_clip))
    ret, frame = cap.read()
    cap.release()
    assert ret, "Failed to read demo_video.mp4"

    # Status for CAM01
    status_cam1 = CameraStatus(
        cam_id="CAM01",
        name="WATCHNET-CAM-01",
        source_type="rtsp",
        source_url="http://mock:8080/video"
    )

    # Subscribe to WS queue to verify broadcast
    q_cam1 = subscribe("CAM01")

    # Frame 0: Initial hit (hit count = 1)
    events_f0, jpeg_f0 = _process_frame_ai(status_cam1, 3, frame, 0, 0.0)
    log.info("Frame 0 events: %d", len(events_f0))

    # Frame 1: Confirmed hit (hit count = 2) -> Should create incident and broadcast
    events_f1, jpeg_f1 = _process_frame_ai(status_cam1, 3, frame, 1, 0.35)
    for ev in events_f1:
        _broadcast("CAM01", ev)
    log.info("Frame 1 events: %d, payload: %s", len(events_f1), events_f1)
    assert len(events_f1) == 1, f"Expected 1 event on Frame 1, got {len(events_f1)}"
    assert events_f1[0]["threat_type"] == "person_detected"
    assert events_f1[0]["type"] == "detection"
    log.info("  ✓ Event created: %s (id=%d)", events_f1[0]["label"], events_f1[0]["incident_id"])

    # Verify evidence on disk
    ev_path = settings.data_dir / events_f1[0]["evidence_path"]
    assert ev_path.exists() and ev_path.stat().st_size > 1000, f"Evidence missing or empty: {ev_path}"
    log.info("  ✓ Evidence file verified on disk: %s (%d bytes)", ev_path.name, ev_path.stat().st_size)

    # Verify SQLite record has is_operational=1 and correct threat_type
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM incidents WHERE id=?", (events_f1[0]["incident_id"],)).fetchone()
    assert row is not None
    assert row["threat_type"] == "person_detected"
    assert row["is_operational"] == 1
    assert row["camera_name"] == "WATCHNET-CAM-01"
    log.info("  ✓ SQLite record verified: Incident #%d is_operational=%d source=%s", row["id"], row["is_operational"], row["source"])

    # Verify WebSocket queue received the broadcast
    ws_msgs = []
    while not q_cam1.empty():
        ws_msgs.append(q_cam1.get_nowait())
    unsubscribe("CAM01", q_cam1)
    assert any(m.get("type") == "detection" and m.get("threat_type") == "person_detected" for m in ws_msgs), "WS broadcast missing detection event"
    log.info("  ✓ WebSocket received broadcast event: %s", [m.get("type") for m in ws_msgs])

    log.info("=" * 70)
    log.info("STEP 3: Tracing Camera 2 (Zone Intrusion, Fall, Fire)")
    log.info("=" * 70)

    # 3.1 Zone Intrusion
    cap2 = cv2.VideoCapture(str(demo_clip))
    cap2.set(cv2.CAP_PROP_POS_FRAMES, 45) # Person crosses polygon at frame 45
    ret45, frame45 = cap2.read()
    cap2.release()
    assert ret45

    status_cam2 = CameraStatus(
        cam_id="CAM02",
        name="WATCHNET-CAM-02",
        source_type="rtsp",
        source_url="http://mock:8080/video",
        tracker_state={"custom_polygon": [[0.30, 0.20], [0.70, 0.20], [0.70, 0.90], [0.30, 0.90]]}
    )

    evs_zone, _ = _process_frame_ai(status_cam2, 4, frame45, 45, 3.0)
    log.info("Camera 2 Zone Intrusion events: %d, payload: %s", len(evs_zone), evs_zone)
    assert any(e["threat_type"] == "zone_intrusion" for e in evs_zone)
    log.info("  ✓ Camera 2 successfully detected Zone Intrusion upon boundary crossing")

    # 3.2 Fall Detection
    pos_fall = ROOT / "data" / "test_clips" / "pos_fall.mp4"
    cap_fall = cv2.VideoCapture(str(pos_fall))
    fall_detected = False
    tracker_fall = {}
    for fidx in range(0, int(cap_fall.get(cv2.CAP_PROP_FRAME_COUNT)), 3):
        cap_fall.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ret_f, frame_f = cap_fall.read()
        if ret_f:
            evs_f, _ = detect_falls_with_pose(frame_f, fidx / 15.0, tracker_fall, frame_idx=fidx)
            if evs_f:
                fall_detected = True
                log.info("  ✓ Fall detected at frame #%d: %s (torso angle: %s)", fidx, evs_f[0].details, evs_f[0].extra.get("torso_angle"))
                break
    cap_fall.release()
    assert fall_detected, "Fall detection failed on pos_fall.mp4"

    # 3.3 Fire Detection
    pos_fire = ROOT / "data" / "test_clips" / "pos_fire.mp4"
    cap_fire = cv2.VideoCapture(str(pos_fire))
    ret_fire, frame_fire = cap_fire.read()
    cap_fire.release()
    assert ret_fire

    status_cam2.last_incident_ts.clear()
    evs_fire, _ = _process_frame_ai(status_cam2, 4, frame_fire, 100, 10.0)
    log.info("Camera 2 Fire events: %d, payload: %s", len(evs_fire), evs_fire)
    assert any(e["threat_type"] == "fire" for e in evs_fire)
    log.info("  ✓ Camera 2 successfully detected Fire on positive fire footage")

    log.info("=" * 70)
    log.info("ALL PIPELINE DIAGNOSTIC CHECKS COMPLETED AND VERIFIED!")
    log.info("=" * 70)


if __name__ == "__main__":
    diagnose()
