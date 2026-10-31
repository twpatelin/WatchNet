"""
WatchNet — Comprehensive Verification Script for Upload Video Pipeline & Test Modes.

Tests:
  1. Normal walking video (demo_1.mp4) in 'all' mode:
     - Verifies NO frame #0 zone intrusion alert.
     - Expected incidents: 0.
  2. Normal walking video (demo_1.mp4) in 'fall_detected' mode:
     - Verifies posture checks reject upright walking.
     - Expected incidents: 0.
  3. Intersection traffic & pedestrian (demo_2.mp4) in 'all' mode:
     - Verifies vehicles and pedestrians do not trigger false alerts.
     - Expected incidents: 0.
  4. Genuine fall video (pos_fall.mp4) in 'fall_detected' mode:
     - Verifies YOLOv8-pose detects collapse and generates 'fall_detected' incident.
     - Verifies NO zone intrusion is triggered.
  5. Person entering security zone (demo_video.mp4) in 'zone_intrusion' mode:
     - Verifies person entering polygon generates 'zone_intrusion' incident.
     - Verifies NO fall detection is triggered.
  6. Database and schema consistency check.
"""
import json
import logging
import sqlite3
import sys
import tempfile
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("watchnet.verify_upload")

# Workspace paths
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.app.config import get_settings
from backend.app.database import init_db, get_conn
from backend.app.core.pipeline import process_video

DEMO_1_PATH = ROOT / "data" / "uploads" / "f5786f453aba4220918afd30c8970875.mp4"
DEMO_2_PATH = ROOT / "data" / "uploads" / "5cb6f42045b7458883bf02ba097e1a6b.mp4"
POS_FALL_PATH = ROOT / "data" / "test_clips" / "pos_fall.mp4"
DEMO_VIDEO_PATH = ROOT / "demo_video.mp4"

s = get_settings()
init_db(s.db_path)


def create_test_video_entry(filename: str, filepath: Path, test_mode: str = "all", custom_polygon: list = None) -> int:
    """Creates a temporary test video entry in SQLite."""
    with get_conn() as conn:
        # Camera
        cam_name = f"TEST-CAM-{test_mode}-{Path(filename).stem}"
        poly_str = json.dumps(custom_polygon) if custom_polygon else ""
        conn.execute(
            "INSERT INTO cameras (name, location, source_type, restricted_zone) VALUES (?,?,?,?)",
            (cam_name, "Test Suite", "upload", poly_str),
        )
        cam_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]

        conn.execute(
            """INSERT INTO videos (camera_id, filename, filepath, status, test_mode, uploaded_by)
               VALUES (?,?,?,?,?,1)""",
            (cam_id, filename, str(filepath), "pending", test_mode),
        )
        video_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    return video_id


def get_video_incidents(video_id: int):
    """Retrieves all incidents for a given video."""
    with get_conn() as conn:
        rows = conn.execute(
            """SELECT i.*, v.test_mode AS v_test_mode
               FROM incidents i
               JOIN videos v ON v.id = i.video_id
               WHERE i.video_id = ?
               ORDER BY i.frame_number ASC""",
            (video_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def cleanup_test_video(video_id: int):
    """Clean up test video and its incidents."""
    with get_conn() as conn:
        conn.execute("DELETE FROM incidents WHERE video_id=?", (video_id,))
        conn.execute("DELETE FROM videos WHERE id=?", (video_id,))


def test_1_demo_1_all_mode():
    log.info("=" * 70)
    log.info("TEST 1: Normal Walking Video (demo_1.mp4) in 'all' Mode")
    log.info("=" * 70)
    assert DEMO_1_PATH.exists(), f"Missing {DEMO_1_PATH}"

    vid = create_test_video_entry("demo_1.mp4", DEMO_1_PATH, test_mode="all")
    try:
        res = process_video(vid, DEMO_1_PATH, test_mode="all")
        incidents = get_video_incidents(vid)

        log.info("Result: %s", res)
        log.info("Incidents recorded: %d", len(incidents))
        for inc in incidents:
            log.info("  Incident #%d: type=%s, frame=%d, conf=%.3f, notes=%s",
                     inc["id"], inc["threat_type"], inc["frame_number"], inc["confidence"], inc["notes"])

        # Verification: demo_1.mp4 has no fall, no fire, and no explicit zone polygon configured.
        # It must NOT produce any zone intrusion at frame 0 or any other frame.
        assert len(incidents) == 0, f"Expected 0 incidents for normal walking clip demo_1.mp4, got {len(incidents)}"
        log.info(">>> TEST 1 PASSED: 0 false alarms recorded on demo_1.mp4 (frame #0 zone intrusion bug resolved!).")
    finally:
        cleanup_test_video(vid)


def test_2_demo_1_fall_test_mode():
    log.info("=" * 70)
    log.info("TEST 2: Normal Walking Video (demo_1.mp4) in 'fall_detected' Test Mode")
    log.info("=" * 70)
    vid = create_test_video_entry("demo_1.mp4", DEMO_1_PATH, test_mode="fall_detected")
    try:
        res = process_video(vid, DEMO_1_PATH, test_mode="fall_detected")
        incidents = get_video_incidents(vid)

        log.info("Result: %s", res)
        log.info("Incidents recorded: %d", len(incidents))
        for inc in incidents:
            log.info("  Incident #%d: type=%s, frame=%d, conf=%.3f", inc["id"], inc["threat_type"], inc["frame_number"], inc["confidence"])

        # Verification: In fall test mode, upright walking MUST be rejected by the pose geometry filters.
        # It must NEVER force a positive result.
        assert len(incidents) == 0, f"Expected 0 incidents for normal walking in fall test mode, got {len(incidents)}"
        log.info(">>> TEST 2 PASSED: 0 false falls in 'fall_detected' mode on normal walking footage.")
    finally:
        cleanup_test_video(vid)


def test_3_demo_2_all_mode():
    log.info("=" * 70)
    log.info("TEST 3: Intersection Traffic & Pedestrian (demo_2.mp4) in 'all' Mode")
    log.info("=" * 70)
    assert DEMO_2_PATH.exists(), f"Missing {DEMO_2_PATH}"

    vid = create_test_video_entry("demo_2.mp4", DEMO_2_PATH, test_mode="all")
    try:
        res = process_video(vid, DEMO_2_PATH, test_mode="all")
        incidents = get_video_incidents(vid)

        log.info("Result: %s", res)
        log.info("Incidents recorded: %d", len(incidents))
        for inc in incidents:
            log.info("  Incident #%d: type=%s, frame=%d, conf=%.3f", inc["id"], inc["threat_type"], inc["frame_number"], inc["confidence"])

        # Verification: demo_2.mp4 has no threats; frame 0 pedestrian and vehicles must not trigger alerts.
        assert len(incidents) == 0, f"Expected 0 incidents for intersection clip demo_2.mp4, got {len(incidents)}"
        log.info(">>> TEST 3 PASSED: 0 false alarms on demo_2.mp4.")
    finally:
        cleanup_test_video(vid)


def test_4_pos_fall_video():
    log.info("=" * 70)
    log.info("TEST 4: Genuine Fall Video (pos_fall.mp4) in 'fall_detected' Test Mode")
    log.info("=" * 70)
    assert POS_FALL_PATH.exists(), f"Missing {POS_FALL_PATH}"

    vid = create_test_video_entry("pos_fall.mp4", POS_FALL_PATH, test_mode="fall_detected")
    try:
        res = process_video(vid, POS_FALL_PATH, test_mode="fall_detected")
        incidents = get_video_incidents(vid)

        log.info("Result: %s", res)
        log.info("Incidents recorded: %d", len(incidents))
        for inc in incidents:
            log.info("  Incident #%d: type=%s, severity=%s, frame=%d, conf=%.3f, source=%s, notes=%s",
                     inc["id"], inc["threat_type"], inc["severity"], inc["frame_number"], inc["confidence"], inc["source"], inc["notes"])

        # Verification: pos_fall.mp4 MUST produce fall_detected incident
        assert len(incidents) >= 1, f"Expected at least 1 fall detection incident, got {len(incidents)}"
        assert all(inc["threat_type"] == "fall_detected" for inc in incidents), "All incidents must be 'fall_detected'"
        assert any(inc["severity"] == "critical" for inc in incidents), "Fall incidents must be critical severity"
        assert all(inc["source"] == "upload" for inc in incidents), "Incident source must be 'upload'"

        log.info(">>> TEST 4 PASSED: Genuine fall detected with pose keypoint analysis and stored as 'fall_detected'!")
    finally:
        cleanup_test_video(vid)


def test_5_demo_video_zone_intrusion():
    log.info("=" * 70)
    log.info("TEST 5: Person Entering Security Zone (demo_video.mp4) in 'zone_intrusion' Mode")
    log.info("=" * 70)
    assert DEMO_VIDEO_PATH.exists(), f"Missing {DEMO_VIDEO_PATH}"

    # Polygon in center: [0.30, 0.20] to [0.70, 0.90]
    # In demo_video.mp4, person starts at x~0.12 (outside polygon) and walks rightwards into the zone.
    zone_polygon = [
        [0.30, 0.20],
        [0.70, 0.20],
        [0.70, 0.90],
        [0.30, 0.90],
    ]
    vid = create_test_video_entry("demo_video.mp4", DEMO_VIDEO_PATH, test_mode="zone_intrusion", custom_polygon=zone_polygon)
    try:
        res = process_video(vid, DEMO_VIDEO_PATH, test_mode="zone_intrusion")
        incidents = get_video_incidents(vid)

        log.info("Result: %s", res)
        log.info("Incidents recorded: %d", len(incidents))
        for inc in incidents:
            log.info("  Incident #%d: type=%s, severity=%s, frame=%d, conf=%.3f, source=%s, notes=%s",
                     inc["id"], inc["threat_type"], inc["severity"], inc["frame_number"], inc["confidence"], inc["source"], inc["notes"])

        # Verification: demo_video.mp4 MUST produce zone_intrusion incident
        assert len(incidents) >= 1, f"Expected at least 1 zone intrusion incident, got {len(incidents)}"
        assert all(inc["threat_type"] == "zone_intrusion" for inc in incidents), "All incidents must be 'zone_intrusion'"
        # Frame number must NOT be 0 (crossing occurs when entering)
        assert all(inc["frame_number"] > 0 for inc in incidents), "Zone intrusion alert must occur when entering, not at frame 0"
        assert all(inc["source"] == "upload" for inc in incidents), "Incident source must be 'upload'"

        log.info(">>> TEST 5 PASSED: Zone intrusion verified upon crossing boundary into polygon!")
    finally:
        cleanup_test_video(vid)


def test_6_database_schema():
    log.info("=" * 70)
    log.info("TEST 6: Database Schema & Source Fields")
    log.info("=" * 70)
    with get_conn() as conn:
        v_cols = [c[1] for c in conn.execute("PRAGMA table_info(videos)").fetchall()]
        i_cols = [c[1] for c in conn.execute("PRAGMA table_info(incidents)").fetchall()]

        assert "test_mode" in v_cols, "videos table missing 'test_mode'"
        assert "source" in i_cols, "incidents table missing 'source'"
        log.info("Videos table columns: %s", v_cols)
        log.info("Incidents table columns: %s", i_cols)
        log.info(">>> TEST 6 PASSED: Database schema properly contains 'test_mode' and 'source' columns.")


def main():
    log.info("STARTING WATCHNET UPLOAD PIPELINE VERIFICATION SUITE")
    test_6_database_schema()
    test_1_demo_1_all_mode()
    test_2_demo_1_fall_test_mode()
    test_3_demo_2_all_mode()
    test_4_pos_fall_video()
    test_5_demo_video_zone_intrusion()
    log.info("=" * 70)
    log.info("ALL VERIFICATION SUITE TESTS PASSED PERFECTLY!")
    log.info("=" * 70)


if __name__ == "__main__":
    main()
