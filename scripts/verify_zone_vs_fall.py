"""
WatchNet Verification Suite: Zone Intrusion vs Fall Detection Separation
Validates all 5 mandatory scenarios using real video footage:
  1. Person outside polygon: 0 intrusion incidents.
  2. Person enters polygon: Exactly 1 ZONE INTRUSION incident.
  3. Person stays inside: No duplicate alerts every frame.
  4. Person falls outside polygon: FALL DETECTED triggers independently.
  5. Drawing/saving polygon without threat: 0 incidents created (and self-intersection rejected).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import time

from backend.app.config import get_settings
from backend.app.database import init_db, get_conn
from backend.app.core.detector import detect_frame
from backend.app.core.threat_engine import (
    analyze_frame_threats,
    update_person_trajectories_and_zones,
    detect_falls_with_pose,
    ThreatEvent,
)
from backend.app.core.live import (
    CameraStatus,
    _process_frame_ai,
    set_camera_zone,
    start_camera,
)
from backend.app.api.live import validate_and_clean_polygon
from fastapi import HTTPException


PEOPLE_VIDEO = ROOT / "data" / "test_clips" / "people_detection_benchmark.mp4"
FALL_VIDEO = ROOT / "data" / "test_clips" / "pos_fall.mp4"


def get_video_frame(video_path: Path, frame_idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"Could not read frame {frame_idx} from {video_path}")
    return frame


def test_scenario_1_person_outside_polygon():
    print("\n--- SCENARIO 1: Person Outside Polygon (Real Footage) ---")
    settings = get_settings()
    init_db(settings.db_path)

    # Real frame containing a person walking
    frame = get_video_frame(PEOPLE_VIDEO, 31)
    h, w = frame.shape[:2]

    # Configure restricted polygon in top-left quadrant (where no person is present)
    # Normalized: X from 0.05 to 0.35, Y from 0.05 to 0.35
    custom_poly = [(0.05, 0.05), (0.35, 0.05), (0.35, 0.35), (0.05, 0.35)]

    tracker_state = {"custom_polygon": custom_poly}
    status = CameraStatus(
        cam_id="CAM_TEST_S1",
        name="TEST-CAM-S1",
        source_type="webcam_push",
        source_url="",
        running=True,
        connected=True,
        restricted_polygon=custom_poly,
        tracker_state=tracker_state,
    )

    with get_conn() as conn:
        conn.execute("DELETE FROM incidents WHERE camera_name='TEST-CAM-S1'")

    events, ann_jpeg = _process_frame_ai(
        status=status,
        db_camera_id=1,
        frame_bgr=frame,
        frame_idx=31,
        ts_sec=1.24,
    )

    with get_conn() as conn:
        count = conn.execute("SELECT COUNT(*) FROM incidents WHERE camera_name='TEST-CAM-S1'").fetchone()[0]

    zone_events = [e for e in events if e.get("threat_type") == "zone_intrusion"]
    print(f"Frame resolution: {w}x{h} px | Zone Polygon: {custom_poly}")
    print(f"Detected persons: {len(status.cached_detections)} | Zone intrusion alerts: {len(zone_events)} | DB Incidents: {count}")

    assert len(zone_events) == 0, f"Expected 0 zone intrusion events, got {len(zone_events)}"
    assert count == 0, f"Expected 0 DB incidents for person outside zone, got {count}"
    assert len(status.cached_detections) > 0, "Person should be detected as normal pedestrian"
    print("PASS: Scenario 1 passed — Person outside polygon generates 0 intrusion incidents.")


def test_scenario_2_person_enters_polygon():
    print("\n--- SCENARIO 2: Person Enters Polygon (Real Footage) ---")
    settings = get_settings()
    init_db(settings.db_path)

    # Real frame where person is at bottom center (around X=345, Y=398 in 768x432 frame)
    frame = get_video_frame(PEOPLE_VIDEO, 31)
    h, w = frame.shape[:2]

    # Configure restricted polygon directly over the walking path
    # Normalized: X from 0.30 to 0.60, Y from 0.70 to 0.99
    custom_poly = [(0.30, 0.70), (0.60, 0.70), (0.60, 0.99), (0.30, 0.99)]

    tracker_state = {"custom_polygon": custom_poly}
    status = CameraStatus(
        cam_id="CAM_TEST_S2",
        name="TEST-CAM-S2",
        source_type="webcam_push",
        source_url="",
        running=True,
        connected=True,
        restricted_polygon=custom_poly,
        tracker_state=tracker_state,
    )

    with get_conn() as conn:
        conn.execute("DELETE FROM incidents WHERE camera_name='TEST-CAM-S2'")

    events, ann_jpeg = _process_frame_ai(
        status=status,
        db_camera_id=1,
        frame_bgr=frame,
        frame_idx=31,
        ts_sec=1.24,
    )

    with get_conn() as conn:
        db_row = conn.execute(
            "SELECT * FROM incidents WHERE camera_name='TEST-CAM-S2' ORDER BY id DESC LIMIT 1"
        ).fetchone()

    zone_events = [e for e in events if e.get("threat_type") == "zone_intrusion"]
    fall_events = [e for e in events if e.get("threat_type") == "fall_detected"]

    print(f"Generated Events: {[e.get('label') for e in events]}")

    assert len(zone_events) == 1, f"Expected exactly 1 zone intrusion event, got {len(zone_events)}"
    assert len(fall_events) == 0, f"Fall detection must NOT trigger on zone intrusion! Got {len(fall_events)}"
    assert db_row is not None, "Incident must be recorded in SQLite DB"
    assert db_row["threat_type"] == "zone_intrusion", f"Expected threat_type='zone_intrusion', got '{db_row['threat_type']}'"
    assert db_row["severity"] == "high", f"Expected severity='high', got '{db_row['severity']}'"
    assert Path(settings.data_dir / db_row["evidence_path"]).exists(), "Evidence frame image must be persisted on disk"

    print(f"SQLite Record: Incident #{db_row['id']} | Type: {db_row['threat_type']} | Sev: {db_row['severity']} | Conf: {db_row['confidence']:.1%}")
    print(f"Saved Evidence Frame: {db_row['evidence_path']}")
    print("PASS: Scenario 2 passed — Person enters polygon creates strictly ZONE INTRUSION incident.")


def test_scenario_3_person_stays_inside_no_duplicates():
    print("\n--- SCENARIO 3: Person Stays Inside — No Duplicate Alerts ---")
    settings = get_settings()
    init_db(settings.db_path)

    custom_poly = [(0.30, 0.70), (0.60, 0.70), (0.60, 0.99), (0.30, 0.99)]
    tracker_state = {"custom_polygon": custom_poly}
    status = CameraStatus(
        cam_id="CAM_TEST_S3",
        name="TEST-CAM-S3",
        source_type="webcam_push",
        source_url="",
        running=True,
        connected=True,
        restricted_polygon=custom_poly,
        tracker_state=tracker_state,
    )

    with get_conn() as conn:
        conn.execute("DELETE FROM incidents WHERE camera_name='TEST-CAM-S3'")

    incidents_recorded = 0

    # Process 5 consecutive frames from people benchmark
    for idx, f_num in enumerate([31, 32, 33, 34, 35]):
        frame = get_video_frame(PEOPLE_VIDEO, f_num)
        events, _ = _process_frame_ai(
            status=status,
            db_camera_id=1,
            frame_bgr=frame,
            frame_idx=f_num,
            ts_sec=float(idx * 0.5),
        )
        zone_events = [e for e in events if e.get("threat_type") == "zone_intrusion"]
        if zone_events:
            incidents_recorded += len(zone_events)
            print(f"Frame #{f_num}: Zone intrusion event generated: {zone_events[0].get('label')}")
        else:
            print(f"Frame #{f_num}: Track continuity maintained — no duplicate alert.")

    with get_conn() as conn:
        total_in_db = conn.execute("SELECT COUNT(*) FROM incidents WHERE camera_name='TEST-CAM-S3'").fetchone()[0]

    print(f"Total incidents recorded in DB across 5 frames: {total_in_db}")
    assert total_in_db == 1, f"Expected exactly 1 incident for continuous presence in zone, got {total_in_db}"
    print("PASS: Scenario 3 passed — Remaining inside polygon does NOT produce duplicate alerts every frame.")


def test_scenario_4_person_falls_outside_polygon():
    print("\n--- SCENARIO 4: Person Falls Outside Polygon (Real Collapse Footage) ---")
    settings = get_settings()
    init_db(settings.db_path)

    # Frame from genuine fall collapse video
    frame = get_video_frame(FALL_VIDEO, 1)
    h, w = frame.shape[:2]

    # Security zone placed on top-right quadrant, far away from the fallen person
    custom_poly = [(0.60, 0.10), (0.95, 0.10), (0.95, 0.40), (0.60, 0.40)]

    tracker_state = {"custom_polygon": custom_poly}
    status = CameraStatus(
        cam_id="CAM_TEST_S4",
        name="TEST-CAM-S4",
        source_type="webcam_push",
        source_url="",
        running=True,
        connected=True,
        restricted_polygon=custom_poly,
        tracker_state=tracker_state,
    )

    with get_conn() as conn:
        conn.execute("DELETE FROM incidents WHERE camera_name='TEST-CAM-S4'")

    # Process 2 frames to satisfy fall temporal confirmation (fall_min_hits = 2)
    events = []
    for f_idx, ts in [(1, 0.1), (2, 0.5)]:
        frame = get_video_frame(FALL_VIDEO, f_idx)
        evs, _ = _process_frame_ai(
            status=status,
            db_camera_id=1,
            frame_bgr=frame,
            frame_idx=f_idx,
            ts_sec=ts,
        )
        if evs:
            events.extend(evs)

    with get_conn() as conn:
        db_row = conn.execute(
            "SELECT * FROM incidents WHERE camera_name='TEST-CAM-S4' ORDER BY id DESC LIMIT 1"
        ).fetchone()

    zone_events = [e for e in events if e.get("threat_type") == "zone_intrusion"]
    fall_events = [e for e in events if e.get("threat_type") == "fall_detected"]

    summary = [f"{e.get('threat_type')}: {e.get('label')} ({e.get('severity')})" for e in events]
    print(f"Generated Events: {summary}")

    assert len(fall_events) == 1, f"Expected 1 fall detection event, got {len(fall_events)}"
    assert len(zone_events) == 0, f"Zone intrusion must NOT trigger when falling outside polygon! Got {len(zone_events)}"
    assert db_row is not None, "Fall incident must be recorded in SQLite"
    assert db_row["threat_type"] == "fall_detected", f"Expected 'fall_detected', got '{db_row['threat_type']}'"
    assert db_row["severity"] == "critical", f"Expected severity='critical', got '{db_row['severity']}'"

    print(f"SQLite Record: Incident #{db_row['id']} | Type: {db_row['threat_type']} | Sev: {db_row['severity']} | Notes: {db_row['notes']}")
    print("PASS: Scenario 4 passed — Fall outside polygon triggers FALL DETECTED independently without zone intrusion.")


def test_scenario_5_drawing_saving_polygon_validation():
    print("\n--- SCENARIO 5: Polygon Validation, Self-Intersection & Clean State ---")
    settings = get_settings()
    init_db(settings.db_path)

    # 1. Reject invalid non-adjacent crossing edges (self-intersecting hourglass)
    # Edge 1 (0.2, 0.2 -> 0.8, 0.8) crosses Edge 3 (0.8, 0.2 -> 0.2, 0.8)
    hourglass_poly = [[0.2, 0.2], [0.8, 0.8], [0.8, 0.2], [0.2, 0.8]]
    rejected = False
    try:
        validate_and_clean_polygon(hourglass_poly)
    except HTTPException as e:
        rejected = True
        print(f"Self-intersecting polygon successfully rejected: HTTP {e.status_code} — {e.detail}")

    assert rejected, "Self-intersecting polygon must be rejected by validate_and_clean_polygon"

    # 2. Reject degenerate polygon with < 3 points
    too_few_pts = [[0.3, 0.3], [0.5, 0.5]]
    rejected_pts = False
    try:
        validate_and_clean_polygon(too_few_pts)
    except HTTPException as e:
        rejected_pts = True
        print(f"Too few points polygon rejected: HTTP {e.status_code} — {e.detail}")
    assert rejected_pts

    # 3. Reject duplicate points that reduce polygon to < 3 vertices
    dup_pts = [[0.3, 0.3], [0.3, 0.3], [0.5, 0.5]]
    rejected_dup = False
    try:
        validate_and_clean_polygon(dup_pts)
    except HTTPException as e:
        rejected_dup = True
        print(f"Duplicate points rejected: HTTP {e.status_code} — {e.detail}")
    assert rejected_dup

    # 4. Accept valid 4-vertex simple polygon (clockwise order)
    valid_poly = [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]]
    cleaned = validate_and_clean_polygon(valid_poly)
    assert len(cleaned) == 4
    print(f"Valid polygon successfully validated and cleaned: {cleaned}")

    # 5. Saving a polygon with 0 persons present must create 0 incidents
    w, h = 640, 480
    blank_frame = np.full((h, w, 3), 100, dtype=np.uint8)
    empty_tracker = {"custom_polygon": cleaned}

    threats, normal = analyze_frame_threats(
        frame_bgr=blank_frame,
        detections=[],
        ts_sec=1.0,
        tracker_state=empty_tracker,
        source_tag="TestCam",
        frame_idx=1,
    )

    assert len(threats) == 0, f"Expected 0 incidents when no threats present, got {len(threats)}"
    print("PASS: Scenario 5 passed — Saving polygon validates geometry, rejects self-intersections, and creates 0 incidents without threats.")


if __name__ == "__main__":
    print("=" * 70)
    print("WATCHNET ZONE INTRUSION VS FALL DETECTION TEST SUITE")
    print("=" * 70)

    try:
        test_scenario_1_person_outside_polygon()
        test_scenario_2_person_enters_polygon()
        test_scenario_3_person_stays_inside_no_duplicates()
        test_scenario_4_person_falls_outside_polygon()
        test_scenario_5_drawing_saving_polygon_validation()

        print("\n" + "=" * 70)
        print("ALL 5 SCENARIOS PASSED WITH 100% SUCCESS.")
        print("=" * 70)
    except Exception as exc:
        print(f"\nTEST SUITE FAILED: {exc}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
