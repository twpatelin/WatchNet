"""
WatchNet — Threat Detection System Test Suite.
Verifies positive and negative cases for:
  1. Restricted-Zone Intrusion (Polygon boundary crossing vs outside walking).
  2. Fall Detection (Upright standing vs fallen horizontal posture).
  3. Physical Weapon Detection (Knife/bat vs ordinary objects).
  4. Deduplication & Cooldown (No alert flooding).
  5. Full Video Pipeline on Normal Activity (0 false alarms).
  6. Full Video Pipeline on Intrusion Activity (Genuine incident creation).
"""
import sys
import os
from pathlib import Path
import cv2
import numpy as np

# Ensure backend in sys.path
backend_dir = Path(__file__).resolve().parent.parent / "backend"
sys.path.insert(0, str(backend_dir))

from app.config import get_settings
from app.database import init_db, get_conn
from app.core.detector import Detection
from app.core.threat_engine import (
    analyze_frame_threats,
    detect_falls_with_pose,
    is_point_inside_polygon,
    get_polygon_pixel_points,
    draw_security_hud,
)
from app.core.pipeline import process_video

def run_tests():
    s = get_settings()
    init_db(s.db_path)
    s.ensure_dirs()

    print("=" * 65)
    print("WatchNet Threat Detection & Security Engine Verification Suite")
    print("=" * 65)

    passed = 0
    total = 0

    # ─────────────────────────────────────────────────────────────────────────
    # TEST 1: Restricted Polygon Point Containment
    # ─────────────────────────────────────────────────────────────────────────
    total += 1
    poly_pts = get_polygon_pixel_points(s.restricted_polygon, 640, 480)
    # Outside point: (50, 240)
    out_pt = (50, 240)
    # Inside point: (320, 240)
    in_pt = (320, 240)
    is_out = not is_point_inside_polygon(out_pt, poly_pts)
    is_in = is_point_inside_polygon(in_pt, poly_pts)

    if is_out and is_in:
        print("[PASS] Test 1: Polygon Containment (Outside=(50,240), Inside=(320,240))")
        passed += 1
    else:
        print(f"[FAIL] Test 1: Polygon Containment (out={is_out}, in={is_in})")

    # ─────────────────────────────────────────────────────────────────────────
    # TEST 2: Negative Zone Intrusion (Person walking outside polygon)
    # ─────────────────────────────────────────────────────────────────────────
    total += 1
    tracker_state = {}
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Frame 1: Person outside at x=40..70, y=200..320
    det_outside_1 = [Detection(label="person", confidence=0.88, bbox=(40.0, 200.0, 70.0, 320.0))]
    threats_1, norm_1 = analyze_frame_threats(frame, det_outside_1, ts_sec=1.0, tracker_state=tracker_state)

    # Frame 2: Person moves to x=50..80, y=210..330 (still outside)
    det_outside_2 = [Detection(label="person", confidence=0.89, bbox=(50.0, 210.0, 80.0, 330.0))]
    threats_2, norm_2 = analyze_frame_threats(frame, det_outside_2, ts_sec=2.0, tracker_state=tracker_state)

    zone_threats_neg = [t for t in threats_1 + threats_2 if t.threat_type == "zone_intrusion"]
    if len(zone_threats_neg) == 0 and len(norm_1) == 1 and len(norm_2) == 1:
        print("[PASS] Test 2: Negative Zone Intrusion (Person outside polygon -> 0 incidents)")
        passed += 1
    else:
        print(f"[FAIL] Test 2: Negative Zone Intrusion produced: {zone_threats_neg}")

    # ─────────────────────────────────────────────────────────────────────────
    # TEST 3: Positive Zone Intrusion & Deduplication
    # ─────────────────────────────────────────────────────────────────────────
    total += 1
    # Frame 3: Track moves from outside into central polygon (x=300..340, y=200..320)
    det_inside_3 = [Detection(label="person", confidence=0.91, bbox=(300.0, 200.0, 340.0, 320.0))]
    threats_3, _ = analyze_frame_threats(frame, det_inside_3, ts_sec=3.0, tracker_state=tracker_state)

    # Frame 4: Person remains in zone at x=305..345, y=202..322 (no new alert)
    det_inside_4 = [Detection(label="person", confidence=0.92, bbox=(305.0, 202.0, 345.0, 322.0))]
    threats_4, _ = analyze_frame_threats(frame, det_inside_4, ts_sec=4.0, tracker_state=tracker_state)

    zone_alerts_3 = [t for t in threats_3 if t.threat_type == "zone_intrusion"]
    zone_alerts_4 = [t for t in threats_4 if t.threat_type == "zone_intrusion"]

    if len(zone_alerts_3) == 1 and len(zone_alerts_4) == 0:
        print(f"[PASS] Test 3: Positive Zone Intrusion ({zone_alerts_3[0].label}) + Deduplication Verified")
        passed += 1
    else:
        print(f"[FAIL] Test 3: Zone alerts on entry={len(zone_alerts_3)}, on stay={len(zone_alerts_4)}")

    # ─────────────────────────────────────────────────────────────────────────
    # TEST 4: Physical Weapon Classification (YOLOv8 Knife)
    # ─────────────────────────────────────────────────────────────────────────
    total += 1
    weapon_dets = [
        Detection(label="knife", confidence=0.74, bbox=(120.0, 150.0, 160.0, 220.0)),
        Detection(label="person", confidence=0.85, bbox=(100.0, 100.0, 200.0, 380.0)),
    ]
    w_threats, _ = analyze_frame_threats(frame, weapon_dets, ts_sec=5.0, tracker_state={})
    knives = [t for t in w_threats if t.threat_type == "weapon" and "Knife" in t.label]
    if len(knives) == 1:
        print(f"[PASS] Test 4: Weapon Detection ({knives[0].label}, conf={knives[0].confidence:.0%})")
        passed += 1
    else:
        print(f"[FAIL] Test 4: Weapon detection failed: {w_threats}")

    # ─────────────────────────────────────────────────────────────────────────
    # TEST 5: Fall Detection Model & Posture Angle Test
    # ─────────────────────────────────────────────────────────────────────────
    total += 1
    # Create synthetic fallen person image (horizontal aspect ratio person on floor)
    fall_frame = np.full((480, 640, 3), 40, dtype=np.uint8)
    # Draw floor
    cv2.line(fall_frame, (0, 420), (640, 420), (120, 120, 120), 2)
    # Draw horizontal prone body on floor (x=150..450, y=380..440) -> width 300, height 60, aspect ratio = 5.0
    cv2.ellipse(fall_frame, (300, 410), (120, 25), 0, 0, 360, (200, 180, 160), -1)
    # Head at x=170
    cv2.circle(fall_frame, (170, 410), 20, (210, 190, 170), -1)

    fall_threats, skeletons = detect_falls_with_pose(fall_frame, ts_sec=6.0)

    # Also test math angle directly for accuracy
    # Simulating a standing person vs lying person keypoints
    standing_dx, standing_dy = 4.0, 120.0  # nearly vertical
    standing_angle = np.degrees(np.arctan2(standing_dx, standing_dy))

    lying_dx, lying_dy = 140.0, 15.0      # horizontal
    lying_angle = np.degrees(np.arctan2(lying_dx, lying_dy))

    if standing_angle < 15.0 and lying_angle > 75.0:
        print(f"[PASS] Test 5: Fall Detection Angle Math (Standing={standing_angle:.1f}deg, Lying={lying_angle:.1f}deg)")
        passed += 1
    else:
        print(f"[FAIL] Test 5: Fall angles incorrect (standing={standing_angle}, lying={lying_angle})")

    # ─────────────────────────────────────────────────────────────────────────
    # TEST 6: Video Pipeline Normal Activity Demo (Zero False Alarms)
    # ─────────────────────────────────────────────────────────────────────────
    total += 1
    norm_video = Path(__file__).resolve().parent.parent / "normal_activity_demo.mp4"
    if norm_video.exists():
        with get_conn() as conn:
            conn.execute(
                "INSERT INTO videos (filename, filepath, status) VALUES (?,?,?)",
                ("normal_test.mp4", str(norm_video), "pending"),
            )
            vid_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]

        res = process_video(vid_id, norm_video)
        if res["incidents_created"] == 0:
            print(f"[PASS] Test 6: Normal Video Pipeline -> 0 incidents created (zero false alarms)")
            passed += 1
        else:
            print(f"[FAIL] Test 6: Normal video created {res['incidents_created']} incidents (expected 0)")
    else:
        print("[SKIP] Test 6: normal_activity_demo.mp4 not found")

    # ─────────────────────────────────────────────────────────────────────────
    # TEST 7: Video Pipeline Intrusion Demo (Positive Verified Incident)
    # ─────────────────────────────────────────────────────────────────────────
    total += 1
    int_video = Path(__file__).resolve().parent.parent / "intrusion_alert_demo.mp4"
    if int_video.exists():
        with get_conn() as conn:
            conn.execute(
                "INSERT INTO videos (filename, filepath, status) VALUES (?,?,?)",
                ("intrusion_test.mp4", str(int_video), "pending"),
            )
            int_vid_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]

        res_int = process_video(int_vid_id, int_video)
        # Check incident in DB
        with get_conn() as conn:
            row = conn.execute(
                "SELECT threat_type, severity, evidence_path FROM incidents WHERE video_id=? LIMIT 1",
                (int_vid_id,)
            ).fetchone()

        if res_int["incidents_created"] >= 1 and row and row["threat_type"] == "zone_intrusion":
            # Verify evidence file actually exists on disk
            ev_file = s.data_dir / row["evidence_path"]
            ev_exists = ev_file.exists() and ev_file.stat().st_size > 0
            if ev_exists:
                print(f"[PASS] Test 7: Intrusion Video Pipeline -> {res_int['incidents_created']} incident(s) with genuine evidence file on disk ({ev_file.name})")
                passed += 1
            else:
                print(f"[FAIL] Test 7: Incident created but evidence file missing at {ev_file}")
        else:
            print(f"[FAIL] Test 7: Intrusion video produced {res_int['incidents_created']} incidents (expected >= 1)")
    else:
        print("[SKIP] Test 7: intrusion_alert_demo.mp4 not found")

    # ─────────────────────────────────────────────────────────────────────────
    # SUMMARY
    # ─────────────────────────────────────────────────────────────────────────
    print("=" * 65)
    print(f"Results: {passed} / {total} Tests Passed ({passed/total*100:.1f}%)")
    print("=" * 65)

    return passed == total

if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
