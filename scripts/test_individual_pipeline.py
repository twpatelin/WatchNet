import os
import sys
import sqlite3
from pathlib import Path
from datetime import datetime, timezone

# Ensure backend modules are on path
BACKEND_DIR = Path(r"C:\Users\HP\.gemini\antigravity\scratch\watchnet-app\backend")
sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings
from app.core.pipeline import process_video
from app.database import get_conn, init_db
from ultralytics import YOLO

def register_video_in_db(video_name: str, video_path: Path) -> int:
    """Inserts a video record in SQLite and returns its ID."""
    with get_conn() as conn:
        cursor = conn.execute(
            """INSERT INTO videos (filename, filepath, status, uploaded_at, camera_id)
               VALUES (?, ?, 'uploaded', ?, 1)""",
            (video_name, str(video_path), datetime.now(timezone.utc).isoformat())
        )
        video_id = cursor.lastrowid
    return video_id

def verify_model(model_path: Path, expected_name: str):
    """Inspects real model file on disk and its class dictionary."""
    if not model_path.exists():
        return {
            "loaded": False,
            "error": f"Weights file missing at {model_path}",
            "classes": {},
            "size_mb": 0.0,
        }
    size_mb = round(model_path.stat().st_size / (1024 * 1024), 2)
    try:
        model = YOLO(str(model_path))
        return {
            "loaded": True,
            "name": expected_name,
            "path": str(model_path),
            "size_mb": size_mb,
            "classes": model.names,
            "num_classes": len(model.names),
        }
    except Exception as e:
        return {
            "loaded": False,
            "error": str(e),
            "size_mb": size_mb,
            "classes": {},
        }

def run_category_test(category_name: str, target_threat_type: str, pos_clip: Path, neg_clip: Path, model_info: dict):
    print("=" * 70)
    print(f"TESTING CATEGORY: {category_name.upper()}")
    print(f"Target Threat Type: {target_threat_type}")
    print(f"Model: {model_info.get('name')} ({model_info.get('size_mb')} MB)")
    print(f"Classes: {model_info.get('classes')}")
    print("-" * 70)

    results = {
        "category": category_name,
        "target_threat": target_threat_type,
        "model_info": model_info,
        "pos_test": {},
        "neg_test": {},
        "passed": False,
        "notes": []
    }

    s = get_settings()

    # 1. POSITIVE VIDEO TEST
    print(f"\n[1/2] Processing POSITIVE video: {pos_clip.name}...")
    pos_vid_id = register_video_in_db(f"test_{category_name}_pos.mp4", pos_clip)
    pos_summary = process_video(pos_vid_id, pos_clip)
    print(f"     Pipeline output: {pos_summary}")

    with get_conn() as conn:
        pos_incidents = conn.execute(
            """SELECT id, threat_type, severity, confidence, frame_number, timestamp_sec, evidence_path, notes
               FROM incidents WHERE video_id = ? ORDER BY id ASC""",
            (pos_vid_id,)
        ).fetchall()

    target_incidents = [r for r in pos_incidents if r["threat_type"] == target_threat_type]
    other_incidents = [r for r in pos_incidents if r["threat_type"] != target_threat_type]

    pos_evidence_valid = False
    if target_incidents:
        first = target_incidents[0]
        ev_file = s.data_dir / first["evidence_path"]
        pos_evidence_valid = ev_file.exists() and ev_file.stat().st_size > 0
        ev_size_kb = round(ev_file.stat().st_size / 1024, 1) if pos_evidence_valid else 0
        print(f"     [PASS] Detected {len(target_incidents)} '{target_threat_type}' incident(s)!")
        print(f"            Top incident: ID={first['id']}, Conf={first['confidence']:.1%}, Frame={first['frame_number']} ({first['timestamp_sec']}s)")
        print(f"            Evidence on disk: {first['evidence_path']} ({ev_size_kb} KB, exists={pos_evidence_valid})")
        print(f"            Notes: {first['notes']}")
    else:
        print(f"     [FAIL] Zero '{target_threat_type}' incidents detected in positive video!")
        if pos_incidents:
            print(f"            Other detections found: {[r['threat_type'] for r in pos_incidents]}")

    results["pos_test"] = {
        "video": pos_clip.name,
        "frames_sampled": pos_summary.get("frames_sampled", 0),
        "target_incidents_count": len(target_incidents),
        "other_incidents_count": len(other_incidents),
        "target_detected": len(target_incidents) > 0,
        "top_confidence": target_incidents[0]["confidence"] if target_incidents else None,
        "evidence_path": target_incidents[0]["evidence_path"] if target_incidents else None,
        "evidence_file_exists": pos_evidence_valid,
        "details": target_incidents[0]["notes"] if target_incidents else None,
    }

    # 2. NEGATIVE VIDEO TEST
    print(f"\n[2/2] Processing NEGATIVE video: {neg_clip.name}...")
    neg_vid_id = register_video_in_db(f"test_{category_name}_neg.mp4", neg_clip)
    neg_summary = process_video(neg_vid_id, neg_clip)
    print(f"     Pipeline output: {neg_summary}")

    with get_conn() as conn:
        neg_incidents = conn.execute(
            """SELECT id, threat_type, severity, confidence, frame_number, timestamp_sec, notes
               FROM incidents WHERE video_id = ? ORDER BY id ASC""",
            (neg_vid_id,)
        ).fetchall()

    neg_false_alarms = [r for r in neg_incidents if r["threat_type"] == target_threat_type]
    all_neg_threats = [r["threat_type"] for r in neg_incidents]

    if not neg_false_alarms:
        print(f"     [PASS] Zero false '{target_threat_type}' alarms in negative control!")
    else:
        print(f"     [WARN] False '{target_threat_type}' alarm detected in negative control: {len(neg_false_alarms)} hits!")
        for fa in neg_false_alarms:
            print(f"            Hit: conf={fa['confidence']:.1%}, notes={fa['notes']}")

    results["neg_test"] = {
        "video": neg_clip.name,
        "frames_sampled": neg_summary.get("frames_sampled", 0),
        "false_alarm_count": len(neg_false_alarms),
        "all_incident_types": all_neg_threats,
        "clean_negative": len(neg_false_alarms) == 0,
    }

    # Overall category outcome
    results["passed"] = (results["pos_test"]["target_detected"] and
                         results["pos_test"]["evidence_file_exists"] and
                         results["neg_test"]["clean_negative"])

    status_str = "PASSED (100% VERIFIED)" if results["passed"] else "FAILED / NEEDS ADJUSTMENT"
    print(f"\n>>> CATEGORY RESULT: {category_name.upper()} => {status_str}")
    return results

def main():
    s = get_settings()
    init_db(s.data_dir / "watchnet.db")
    clips_dir = Path(r"C:\Users\HP\.gemini\antigravity\scratch\watchnet-app\data\test_clips")
    backend_dir = Path(r"C:\Users\HP\.gemini\antigravity\scratch\watchnet-app\backend")

    print("\n" + "=" * 80)
    print(" WATCHNET COMPREHENSIVE INDIVIDUAL THREAT VERIFICATION")
    print(" Testing Remaining 5 Categories: Smoke, Firearm, Knife, Violence, Falls")
    print("=" * 80)

    # Inspect all relevant models
    models = {
        "smoke": verify_model(backend_dir / "models" / "fire_smoke_yolov8n.pt", "D-Fire Smoke/Fire YOLOv8n"),
        "firearm": verify_model(backend_dir / "models" / "firearm_yolov8n.pt", "Subh775 Firearm YOLOv8n"),
        "knife": verify_model(backend_dir / "models" / "knife_yolov8n.pt", "Fine-tuned Knife YOLOv8n"),
        "violence": verify_model(backend_dir / "models" / "fight_yolov8n.pt", "Musawer14 Fight YOLOv8n"),
        "fall": verify_model(backend_dir / "yolov8n-pose.pt", "YOLOv8n-Pose Keypoint Extractor"),
    }

    test_matrix = [
        {
            "category": "Smoke Detection",
            "threat_type": "smoke",
            "pos": clips_dir / "test_smoke_positive.mp4",
            "neg": clips_dir / "test_smoke_negative.mp4",
            "model_key": "smoke",
        },
        {
            "category": "Firearm Detection",
            "threat_type": "firearm",
            "pos": clips_dir / "test_firearm_positive.mp4",
            "neg": clips_dir / "test_firearm_negative.mp4",
            "model_key": "firearm",
        },
        {
            "category": "Edged Weapon (Knife)",
            "threat_type": "weapon",
            "pos": clips_dir / "test_knife_positive.mp4",
            "neg": clips_dir / "test_knife_negative.mp4",
            "model_key": "knife",
        },
        {
            "category": "Violence / Fighting",
            "threat_type": "violence",
            "pos": clips_dir / "test_violence_positive.mp4",
            "neg": clips_dir / "test_violence_negative.mp4",
            "model_key": "violence",
        },
        {
            "category": "Fall Detection",
            "threat_type": "fall_detected",
            "pos": clips_dir / "test_fall_positive.mp4",
            "neg": clips_dir / "test_fall_negative.mp4",
            "model_key": "fall",
        },
    ]

    all_results = []
    for item in test_matrix:
        res = run_category_test(
            category_name=item["category"],
            target_threat_type=item["threat_type"],
            pos_clip=item["pos"],
            neg_clip=item["neg"],
            model_info=models[item["model_key"]],
        )
        all_results.append(res)

    print("\n" + "=" * 80)
    print(" SUMMARY MATRIX FOR ALL 5 CATEGORIES")
    print("=" * 80)
    for r in all_results:
        pos_stat = "DETECTED" if r["pos_test"]["target_detected"] else "MISSED"
        top_conf = f"{r['pos_test']['top_confidence']:.1%}" if r["pos_test"]["top_confidence"] else "N/A"
        neg_stat = "CLEAN (0 false alerts)" if r["neg_test"]["clean_negative"] else f"{r['neg_test']['false_alarm_count']} false alert(s)"
        ev_stat = "SAVED (disk verified)" if r["pos_test"]["evidence_file_exists"] else "NO EVIDENCE"
        overall = "PASS" if r["passed"] else "FAIL"
        print(f"[{overall}] {r['category']:<24} | Pos: {pos_stat} ({top_conf}) | Neg: {neg_stat:<22} | Ev: {ev_stat}")

if __name__ == "__main__":
    main()
