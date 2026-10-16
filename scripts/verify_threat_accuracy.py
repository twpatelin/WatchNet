"""
WatchNet — Comprehensive Validation Suite for Threat & False Detection Verification.

Tests 5 critical scenarios:
  Scenario 1: Normal indoor scene with dark bottle/cylinder on floor (Incident #68 regression test) -> NO false smoke alert
  Scenario 2: Person sitting in front of laptop camera / walking / upright (Incident #61 regression test) -> NO false fall alert
  Scenario 3: Genuine fall video (pos_fall.mp4 / test_fall_positive.mp4) -> Verified fall detected
  Scenario 4: Genuine smoke and fire footage (pos_smoke_dfire.mp4 / 48ca71e9...) -> Verified fire and smoke detected
  Scenario 5: Clean normal footage without threats (neg_clean_room.mp4) -> 0 threats detected
"""
import sys
import os
import cv2
import numpy as np
from pathlib import Path

# Add backend to path
BACKEND_DIR = Path(r"C:\Users\HP\.gemini\antigravity\scratch\watchnet-app\backend").resolve()
sys.path.insert(0, str(BACKEND_DIR))

from app.core.threat_engine import analyze_frame_threats
from app.core.detector import detect_frame
from app.config import get_settings

def run_tests():
    settings = get_settings()
    data_dir = settings.data_dir
    print("=" * 70)
    print("WATCHNET SURVEILLANCE & THREAT DETECTION VALIDATION SUITE")
    print(f"Fire Conf Min:  {settings.fire_conf_min:.2f}")
    print(f"Smoke Conf Min: {settings.smoke_conf_min:.2f} (Temporal: {settings.smoke_min_hits} hits / {settings.smoke_temporal_window_sec}s)")
    print(f"Fall Conf Min:  {settings.fall_min_conf:.2f} (Torso: >={settings.fall_torso_angle_min_deg}deg, Temporal: {settings.fall_min_hits} hits)")
    print("=" * 70)

    results = {}

    # ─────────────────────────────────────────────────────────────────────────
    # SCENARIO 1: Normal indoor scene with dark cylindrical object on tiled floor
    # Regression test for Incident #68 (false smoke detection)
    # ─────────────────────────────────────────────────────────────────────────
    print("\n[TEST 1] Normal indoor floor with dark object (Incident #68 test)...")
    inc68_path = data_dir / "evidence" / "camCAM01_f91_smoke_01m07s.jpg"
    assert inc68_path.exists(), f"Missing {inc68_path}"
    img68 = cv2.imread(str(inc68_path))
    raw_dets = detect_frame(img68, conf=settings.yolo_conf)
    tracker_state_1 = {}
    threats_1, _ = analyze_frame_threats(img68, raw_dets, ts_sec=0.0, tracker_state=tracker_state_1, source_tag="CAM01_Test", frame_idx=91)
    
    smoke_events_1 = [e for e in threats_1 if e.threat_type == "smoke"]
    if len(smoke_events_1) == 0:
        print("  PASS: Dark cylinder on tiled floor correctly REJECTED as smoke (0 false alerts).")
        results["Scenario 1 (Floor dark object -> No smoke)"] = "PASS"
    else:
        print(f"  FAIL: False smoke event generated: {smoke_events_1}")
        results["Scenario 1 (Floor dark object -> No smoke)"] = "FAIL"

    # ─────────────────────────────────────────────────────────────────────────
    # SCENARIO 2: Person sitting / close-up in front of webcam / walking upright
    # Regression test for Incident #61 (false fall detection)
    # ─────────────────────────────────────────────────────────────────────────
    print("\n[TEST 2] Person sitting in webcam frame & walking upright (Incident #61 test)...")
    inc61_path = data_dir / "evidence" / "camCAM05_f13_fall_detected_197m14s.jpg"
    assert inc61_path.exists(), f"Missing {inc61_path}"
    img61 = cv2.imread(str(inc61_path))
    raw_dets_2 = detect_frame(img61, conf=settings.yolo_conf)
    tracker_state_2 = {}
    threats_2, _ = analyze_frame_threats(img61, raw_dets_2, ts_sec=0.0, tracker_state=tracker_state_2, source_tag="CAM05_Webcam", frame_idx=13)
    
    fall_events_2 = [e for e in threats_2 if e.threat_type == "fall_detected"]

    # Also test walking upright video
    walk_vid_path = data_dir / "test_clips" / "test_fall_negative.mp4"
    cap = cv2.VideoCapture(str(walk_vid_path))
    f_idx = 0
    walk_falls = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        f_idx += 1
        if f_idx % 5 == 0:
            ts = f_idx / 25.0
            r_dets = detect_frame(frame, conf=settings.yolo_conf)
            t_evs, _ = analyze_frame_threats(frame, r_dets, ts_sec=ts, tracker_state=tracker_state_2, source_tag="Walk_Neg", frame_idx=f_idx)
            walk_falls += len([e for e in t_evs if e.threat_type == "fall_detected"])
    cap.release()

    if len(fall_events_2) == 0 and walk_falls == 0:
        print("  PASS: Sitting person & walking person correctly REJECTED as fall (0 false alerts).")
        results["Scenario 2 (Sitting/Walking -> No fall)"] = "PASS"
    else:
        print(f"  FAIL: False fall events: webcam={len(fall_events_2)}, walking={walk_falls}")
        results["Scenario 2 (Sitting/Walking -> No fall)"] = "FAIL"

    # ─────────────────────────────────────────────────────────────────────────
    # SCENARIO 3: Genuine fall video
    # ─────────────────────────────────────────────────────────────────────────
    print("\n[TEST 3] Genuine fall video (test_fall_positive.mp4)...")
    fall_vid_path = data_dir / "test_clips" / "test_fall_positive.mp4"
    cap = cv2.VideoCapture(str(fall_vid_path))
    f_idx = 0
    tracker_state_3 = {}
    fall_detected_count = 0
    best_fall_event = None
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        f_idx += 1
        if f_idx % 5 == 0:
            ts = f_idx / 25.0
            r_dets = detect_frame(frame, conf=settings.yolo_conf)
            t_evs, _ = analyze_frame_threats(frame, r_dets, ts_sec=ts, tracker_state=tracker_state_3, source_tag="Fall_Pos", frame_idx=f_idx)
            for e in t_evs:
                if e.threat_type == "fall_detected":
                    fall_detected_count += 1
                    best_fall_event = e
    cap.release()

    if fall_detected_count > 0:
        print(f"  PASS: Genuine fall detected successfully! ({fall_detected_count} hits, conf={best_fall_event.confidence:.1%}, label='{best_fall_event.label}')")
        results["Scenario 3 (Genuine fall -> Confirmed fall)"] = "PASS"
    else:
        print("  FAIL: Genuine fall was missed.")
        results["Scenario 3 (Genuine fall -> Confirmed fall)"] = "FAIL"

    # ─────────────────────────────────────────────────────────────────────────
    # SCENARIO 4: Genuine smoke and fire footage
    # ─────────────────────────────────────────────────────────────────────────
    print("\n[TEST 4] Genuine smoke & fire video (pos_smoke_dfire.mp4 & real fire video)...")
    # 4A. Smoke
    smoke_vid_path = data_dir / "test_clips" / "pos_smoke_dfire.mp4"
    cap = cv2.VideoCapture(str(smoke_vid_path))
    f_idx = 0
    tracker_state_4a = {}
    smoke_detected_count = 0
    best_smoke = None
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        f_idx += 1
        if f_idx % 5 == 0:
            ts = f_idx / 25.0
            r_dets = detect_frame(frame, conf=settings.yolo_conf)
            t_evs, _ = analyze_frame_threats(frame, r_dets, ts_sec=ts, tracker_state=tracker_state_4a, source_tag="Smoke_Pos", frame_idx=f_idx)
            for e in t_evs:
                if e.threat_type == "smoke":
                    smoke_detected_count += 1
                    best_smoke = e
    cap.release()

    # 4B. Fire
    fire_vid_path = data_dir / "uploads" / "48ca71e97e0141999decc340106d7fd7.mp4"
    cap = cv2.VideoCapture(str(fire_vid_path))
    f_idx = 0
    tracker_state_4b = {}
    fire_detected_count = 0
    best_fire = None
    while cap.isOpened() and f_idx < 40:
        ret, frame = cap.read()
        if not ret:
            break
        f_idx += 1
        if f_idx % 5 == 0:
            ts = f_idx / 29.97
            r_dets = detect_frame(frame, conf=settings.yolo_conf)
            t_evs, _ = analyze_frame_threats(frame, r_dets, ts_sec=ts, tracker_state=tracker_state_4b, source_tag="Fire_Pos", frame_idx=f_idx)
            for e in t_evs:
                if e.threat_type == "fire":
                    fire_detected_count += 1
                    best_fire = e
    cap.release()

    if smoke_detected_count > 0 and fire_detected_count > 0:
        print(f"  PASS: Genuine smoke detected ({smoke_detected_count} hits, conf={best_smoke.confidence:.1%}) & Fire detected ({fire_detected_count} hits, conf={best_fire.confidence:.1%}).")
        results["Scenario 4 (Genuine smoke & fire -> Detected)"] = "PASS"
    else:
        print(f"  FAIL: Smoke hits={smoke_detected_count}, Fire hits={fire_detected_count}")
        results["Scenario 4 (Genuine smoke & fire -> Detected)"] = "FAIL"

    # ─────────────────────────────────────────────────────────────────────────
    # SCENARIO 5: Clean normal footage without threat
    # ─────────────────────────────────────────────────────────────────────────
    print("\n[TEST 5] Clean normal room video (neg_clean_room.mp4)...")
    clean_vid_path = data_dir / "test_clips" / "neg_clean_room.mp4"
    cap = cv2.VideoCapture(str(clean_vid_path))
    f_idx = 0
    tracker_state_5 = {}
    threat_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        f_idx += 1
        if f_idx % 5 == 0:
            ts = f_idx / 25.0
            r_dets = detect_frame(frame, conf=settings.yolo_conf)
            t_evs, _ = analyze_frame_threats(frame, r_dets, ts_sec=ts, tracker_state=tracker_state_5, source_tag="Clean_Neg", frame_idx=f_idx)
            threat_count += len(t_evs)
    cap.release()

    if threat_count == 0:
        print(f"  PASS: Clean normal room produced 0 false alerts across {f_idx} frames.")
        results["Scenario 5 (Clean room -> 0 false alerts)"] = "PASS"
    else:
        print(f"  FAIL: Clean room generated {threat_count} threats!")
        results["Scenario 5 (Clean room -> 0 false alerts)"] = "FAIL"

    print("\n" + "=" * 70)
    print("FINAL SUMMARY OF REAL PIPELINE TESTS:")
    for k, v in results.items():
        print(f"  [{v}] {k}")
    all_passed = all(v == "PASS" for v in results.values())
    print("=" * 70)
    print("ALL TESTS PASSED: " + ("YES" if all_passed else "NO"))
    return all_passed

if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
