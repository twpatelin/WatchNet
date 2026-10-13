"""
WatchNet — Automated Interactive Restricted Zone Drawing & Intrusion Validation Suite

Validates:
  1. API: Saving normalized polygon coordinates for a camera (update_camera_zone)
  2. Database Persistence: Verifies coordinates are saved in SQLite cameras.restricted_zone
  3. API: Restoring zone on list_cameras
  4. Validation: Rejection of incomplete polygons (< 3 points) with HTTP 400
  5. Coordinate Conversion: Normalized (0-1) to video pixel dimensions in threat_engine
  6. Intrusion Rule: Person's bottom-center point (feet: cx=(x1+x2)/2, cy=y2) triggers intrusion ONLY inside saved polygon
  7. Negative Control: Person outside saved polygon does NOT trigger intrusion
  8. Clear Zone: Clearing zone removes polygon from DB and deactivates intrusion detection
  9. OpenCV Security HUD Overlay: Renders custom polygon correctly on canvas
"""
import sys
import json
import sqlite3
import numpy as np
from pathlib import Path

BACKEND_DIR = Path(r"C:\Users\HP\.gemini\antigravity\scratch\watchnet-app\backend").resolve()
sys.path.insert(0, str(BACKEND_DIR))

from fastapi import HTTPException
from app.config import get_settings
from app.database import get_conn, init_db
from app.api.live import update_camera_zone, list_cameras, ZoneUpdate
from app.core.threat_engine import (
    analyze_frame_threats,
    get_polygon_pixel_points,
    is_point_inside_polygon,
    draw_security_hud
)
from app.core.detector import Detection
from app.core.live import set_camera_zone

def run_tests():
    settings = get_settings()
    init_db(settings.db_path)

    print("=" * 75)
    print("WATCHNET INTERACTIVE RESTRICTED ZONE VALIDATION SUITE")
    print("=" * 75)

    results = {}
    admin_user = {"id": 1, "name": "Admin User", "email": "admin@watchnet.local", "role": "admin"}

    # 1. Test incomplete polygon rejection (< 3 points)
    print("\n[1] Testing Polygon Validation: Rejecting incomplete polygons (< 3 points)...")
    try:
        update_camera_zone(
            "WATCHNET-CAM-01",
            ZoneUpdate(polygon=[[0.1, 0.1], [0.5, 0.1]]),  # Only 2 points
            user=admin_user,
        )
        print("  [FAIL] Did not reject incomplete polygon!")
        results["Incomplete Polygon Validation"] = "FAIL"
    except HTTPException as exc:
        if exc.status_code == 400 and "at least 3 vertices" in str(exc.detail):
            print(f"  [PASS] Correctly rejected 2-point incomplete polygon with HTTP {exc.status_code}: {exc.detail}")
            results["Incomplete Polygon Validation"] = "PASS"
        else:
            print(f"  [FAIL] Unexpected exception: {exc}")
            results["Incomplete Polygon Validation"] = "FAIL"

    # 2. Test saving a 4-point custom polygon on WATCHNET-CAM-01
    print("\n[2] Testing Save Zone with Normalized Coordinates...")
    test_polygon = [
        [0.25, 0.30],
        [0.75, 0.30],
        [0.75, 0.80],
        [0.25, 0.80]
    ]
    save_res = update_camera_zone(
        "WATCHNET-CAM-01",
        ZoneUpdate(polygon=test_polygon),
        user=admin_user,
    )
    assert save_res["restricted_zone"] == test_polygon
    print(f"  [PASS] update_camera_zone succeeded: {save_res['message']}")
    results["Save Zone API"] = "PASS"

    # 3. Verify SQLite database persistence
    print("\n[3] Verifying SQLite Database Persistence...")
    with get_conn() as conn:
        row = conn.execute("SELECT restricted_zone FROM cameras WHERE name='WATCHNET-CAM-01'").fetchone()
        assert row is not None, "Camera row not found"
        saved_db_raw = row["restricted_zone"]
        saved_db_list = json.loads(saved_db_raw)
        assert len(saved_db_list) == 4, f"Expected 4 points, got {len(saved_db_list)}"
        print(f"  [PASS] SQLite stored zone JSON: {saved_db_raw}")
        results["Database Persistence"] = "PASS"

    # 4. Verify Restore on Camera List Endpoint
    print("\n[4] Verifying Restore Zone on Camera List Endpoint...")
    cams = list_cameras(user=admin_user)
    cam1 = next((c for c in cams if c["name"] == "WATCHNET-CAM-01"), None)
    assert cam1 is not None
    assert cam1["restricted_zone"] == test_polygon
    print(f"  [PASS] list_cameras restored zone: {cam1['restricted_zone']}")
    results["API Restore on Reopen"] = "PASS"

    # 5. Test OpenCV Conversion & Intrusion Rule:
    # Frame size: 640 x 480
    # Saved polygon: (0.25*640, 0.30*480) -> (160, 144) to (480, 384)
    print("\n[5] Testing Feet Bounding-Box Bottom-Center Intrusion Detection...")
    w_img, h_img = 640, 480
    poly_pts = get_polygon_pixel_points(test_polygon, w_img, h_img)
    print(f"  Converted pixel polygon points: {poly_pts.tolist()}")

    # Person A: Inside the polygon
    # Bounding box: x1=200, y1=150, x2=260, y2=300 -> cx=230, cy=300 (feet)
    # Inside polygon [160..480, 144..384]? 230 in [160, 480] and 300 in [144, 384] -> YES!
    person_inside = Detection(
        bbox=(200.0, 150.0, 260.0, 300.0),
        confidence=0.88,
        label="person"
    )

    # Person B: Outside the polygon
    # Bounding box: x1=50, y1=150, x2=110, y2=300 -> cx=80, cy=300 (feet)
    # Outside polygon? 80 < 160 -> OUTSIDE!
    person_outside = Detection(
        bbox=(50.0, 150.0, 110.0, 300.0),
        confidence=0.85,
        label="person"
    )

    blank_frame = np.zeros((h_img, w_img, 3), dtype=np.uint8)

    # Run Person B (Outside)
    tracker_state_out = {"custom_polygon": test_polygon}
    threats_out, normal_out = analyze_frame_threats(
        blank_frame, [person_outside], ts_sec=1.0, tracker_state=tracker_state_out, source_tag="TestCam", frame_idx=1
    )
    zone_threats_out = [e for e in threats_out if e.threat_type == "zone_intrusion"]
    if len(zone_threats_out) == 0:
        print("  [PASS] Person outside polygon: 0 intrusion threats triggered.")
        results["Outside Zone -> No Intrusion"] = "PASS"
    else:
        print(f"  [FAIL] Unexpected zone intrusion for outside person: {zone_threats_out}")
        results["Outside Zone -> No Intrusion"] = "FAIL"

    # Run Person A (Inside)
    tracker_state_in = {"custom_polygon": test_polygon}
    threats_in, normal_in = analyze_frame_threats(
        blank_frame, [person_inside], ts_sec=1.0, tracker_state=tracker_state_in, source_tag="TestCam", frame_idx=1
    )
    zone_threats_in = [e for e in threats_in if e.threat_type == "zone_intrusion"]
    if len(zone_threats_in) == 1 and zone_threats_in[0].confidence == 0.88:
        print(f"  [PASS] Person inside polygon: Zone intrusion successfully triggered! (Label: '{zone_threats_in[0].label}', Details: '{zone_threats_in[0].details}')")
        results["Inside Zone -> Confirmed Intrusion"] = "PASS"
    else:
        print(f"  [FAIL] Expected 1 zone intrusion, got: {zone_threats_in}")
        results["Inside Zone -> Confirmed Intrusion"] = "FAIL"

    # 6. Test Clear Zone
    print("\n[6] Testing Clear Zone...")
    clear_res = update_camera_zone(
        "WATCHNET-CAM-01",
        ZoneUpdate(polygon=[]),
        user=admin_user,
    )
    assert clear_res["restricted_zone"] is None
    with get_conn() as conn:
        row = conn.execute("SELECT restricted_zone FROM cameras WHERE name='WATCHNET-CAM-01'").fetchone()
        assert row["restricted_zone"] == "", f"Expected empty string in DB, got: {row['restricted_zone']}"
    print("  [PASS] Zone cleared from DB successfully.")

    # With zone cleared, Person A should NOT trigger intrusion
    tracker_state_cleared = {"custom_polygon": []}
    threats_cleared, _ = analyze_frame_threats(
        blank_frame, [person_inside], ts_sec=2.0, tracker_state=tracker_state_cleared, source_tag="TestCam", frame_idx=2
    )
    zone_threats_cleared = [e for e in threats_cleared if e.threat_type == "zone_intrusion"]
    if len(zone_threats_cleared) == 0:
        print("  [PASS] Cleared zone produces 0 intrusions for pedestrian.")
        results["Cleared Zone -> Deactivated"] = "PASS"
    else:
        print(f"  [FAIL] Intrusion triggered when zone was cleared: {zone_threats_cleared}")
        results["Cleared Zone -> Deactivated"] = "FAIL"

    # 7. Test OpenCV Security HUD Overlay
    print("\n[7] Testing OpenCV Security HUD Overlay with Custom Polygon...")
    hud_frame = draw_security_hud(
        blank_frame, [person_inside], zone_threats_in, draw_zone=True, tracker_state={"custom_polygon": test_polygon}
    )
    assert hud_frame.shape == blank_frame.shape
    # Check that pixels inside the polygon were drawn on
    poly_pixel_sample = hud_frame[200, 300]
    assert np.any(poly_pixel_sample > 0), "Polygon overlay pixels were not rendered"
    print("  [PASS] OpenCV Security HUD correctly rendered custom polygon overlay.")
    results["OpenCV HUD Overlay"] = "PASS"

    print("\n" + "=" * 75)
    print("FINAL SUMMARY OF INTERACTIVE RESTRICTED ZONE TESTS:")
    for k, v in results.items():
        print(f"  [{v}] {k}")
    all_passed = all(v == "PASS" for v in results.values())
    print("=" * 75)
    print("ALL TESTS PASSED: " + ("YES" if all_passed else "NO"))
    return all_passed

if __name__ == "__main__":
    ok = run_tests()
    sys.exit(0 if ok else 1)
