"""
WatchNet Read-Only Fall Detection Benchmark: Le2i Dataset
Evaluates the existing pose-based fall detection engine (backend/yolov8n-pose.pt
and detect_falls_with_pose) against real fall and normal-activity videos.
Does not modify any WatchNet application files, database records, camera settings, or UI components.

Usage:
    python scripts/benchmark_fall_le2i.py
    python scripts/benchmark_fall_le2i.py --dataset-dir data/datasets/le2i --max-videos 20
"""

import os
import sys
import glob
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import cv2
import numpy as np

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import get_settings
from backend.app.core.threat_engine import get_pose_model, detect_falls_with_pose


def parse_le2i_annotation(annot_path: Path) -> Dict[str, any]:
    """
    Parses a Le2i annotation text file.
    Standard Le2i format contains 4 integers (comma or newline separated):
        fall_start_frame, fall_end_frame, person_start_frame, person_end_frame
    If fall_start == 0 and fall_end == 0, the video depicts normal daily living (non-fall).
    """
    if not annot_path.exists():
        return {"has_fall": False, "fall_start": 0, "fall_end": 0, "annotated": False}

    try:
        with open(annot_path, "r", encoding="utf-8") as f:
            content = f.read().replace(",", " ").split()
            nums = [int(v) for v in content if v.strip().isdigit()]
            if len(nums) >= 2:
                f_start = nums[0]
                f_end = nums[1]
                has_fall = (f_start > 0 and f_end >= f_start)
                return {
                    "has_fall": has_fall,
                    "fall_start": f_start,
                    "fall_end": f_end,
                    "annotated": True,
                }
    except Exception as exc:
        print(f"[WARN] Error reading Le2i annotation file {annot_path}: {exc}")

    return {"has_fall": False, "fall_start": 0, "fall_end": 0, "annotated": False}


def find_le2i_video_pairs(dataset_dir: Path) -> List[Tuple[Path, Optional[Path], str]]:
    """
    Finds Le2i video files (.avi, .mp4) and matching annotation files.
    Supports official Le2i room subdirectories: Home, Coffee_room, Office, Lecture_room.
    """
    valid_exts = {".avi", ".mp4", ".mov", ".mkv"}
    pairs: List[Tuple[Path, Optional[Path], str]] = []

    rooms = ["Home", "Coffee_room", "Office", "Lecture_room"]
    checked_dirs = []

    for room in rooms:
        room_dir = dataset_dir / room
        if room_dir.is_dir():
            checked_dirs.append(room_dir)

    if not checked_dirs:
        # Fallback to direct inspection of dataset_dir
        checked_dirs = [dataset_dir]

    for root_dir in checked_dirs:
        # Check standard Le2i video subfolders
        video_dirs = [root_dir / "Videos", root_dir / "videos", root_dir]
        for v_dir in video_dirs:
            if not v_dir.is_dir():
                continue
            for v_path in v_dir.glob("*.*"):
                if v_path.suffix.lower() not in valid_exts:
                    continue

                stem = v_path.stem
                room_name = root_dir.name if root_dir != dataset_dir else "General"

                # Look for matching annotation in Annotation_end or annotations
                candidate_annots = [
                    root_dir / "Annotation_end" / f"{stem}.txt",
                    root_dir / "annotation_end" / f"{stem}.txt",
                    root_dir / "annotations" / f"{stem}.txt",
                    root_dir / "Annotations" / f"{stem}.txt",
                    v_path.parent / f"{stem}.txt",
                ]

                annot_file = None
                for a_p in candidate_annots:
                    if a_p.is_file():
                        annot_file = a_p
                        break

                pairs.append((v_path, annot_file, room_name))

    return pairs


def infer_activity_type(video_path: Path, has_fall: bool) -> str:
    """Classifies the test clip scenario for granular false-positive reporting."""
    if has_fall:
        return "fall"
    name = video_path.stem.lower()
    parent = video_path.parent.name.lower()
    combined = f"{name} {parent}"

    if any(k in combined for k in ["sit", "chair", "sofa_sit", "table"]):
        return "sitting"
    elif any(k in combined for k in ["bend", "pick", "shoe", "floor_object"]):
        return "bending"
    elif any(k in combined for k in ["walk", "pass", "move", "enter"]):
        return "walking"
    elif any(k in combined for k in ["lie", "sleep", "sofa_lie", "bed"]):
        return "lying_down"
    return "normal_adl"


def run_benchmark(dataset_dir: Path, max_videos: int = 50, sample_stride: int = 2) -> Dict[str, any]:
    print("=" * 76)
    print(" WATCHNET READ-ONLY BENCHMARK: FALL DETECTION (LE2I EVALUATION) ")
    print("=" * 76)
    print(f"Target Dataset Path: {dataset_dir.resolve()}")

    # 1. Verify Pose Model
    s = get_settings()
    pose_m = get_pose_model()
    if pose_m is None:
        print("[ERROR] Pose model could not be loaded from backend/yolov8n-pose.pt")
        print("Please ensure the model file exists before running the benchmark.")
        return {}

    print(f"Loaded Pose Model: {s.pose_model}")
    print(f"Detection Threshold: conf={s.fall_min_conf}, angle_min={s.fall_torso_angle_min_deg}deg")

    # 2. Check Dataset
    pairs = find_le2i_video_pairs(dataset_dir)
    if not pairs:
        print("\n" + "!" * 76)
        print(" [DATASET NOT FOUND] No Le2i video files were found in:")
        print(f"   {dataset_dir.resolve()}")
        print("!" * 76)
        print("\nTo evaluate on the Le2i Fall Dataset:")
        print("  1. Download Le2i video clips (.avi / .mp4) and Annotation_end text files.")
        print("  2. Place them in:")
        print(f"       {dataset_dir.resolve() / 'Home' / 'Videos'}")
        print(f"       {dataset_dir.resolve() / 'Home' / 'Annotation_end'}")
        print("       (Or Coffee_room, Office, Lecture_room)")
        print("  3. Re-run this script:")
        print("       python scripts/benchmark_fall_le2i.py")
        print("\nRunning demonstration baseline test on existing repository clips instead...")
        return run_local_baseline_evaluation(sample_stride)

    total_available = len(pairs)
    if max_videos and max_videos < total_available:
        pairs = pairs[:max_videos]

    print(f"\nEvaluating {len(pairs)} video clips (out of {total_available} available)...")

    # 3. Benchmark Counters
    tp = 0  # GT Fall Video -> Fall detected
    fn = 0  # GT Fall Video -> Fall missed
    tn = 0  # GT Normal Video -> 0 fall alerts
    fp = 0  # GT Normal Video -> False alarm triggered

    activity_breakdown = {
        "walking": {"total": 0, "fp": 0},
        "sitting": {"total": 0, "fp": 0},
        "bending": {"total": 0, "fp": 0},
        "lying_down": {"total": 0, "fp": 0},
        "normal_adl": {"total": 0, "fp": 0},
    }

    latencies_sec: List[float] = []
    video_reports: List[Dict[str, any]] = []

    for v_idx, (v_path, a_path, room) in enumerate(pairs, 1):
        cap = cv2.VideoCapture(str(v_path))
        if not cap.isOpened():
            print(f"[WARN] Cannot open video: {v_path}")
            continue

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        annot = parse_le2i_annotation(a_path) if a_path else {"has_fall": False, "fall_start": 0, "fall_end": 0}
        gt_fall = annot["has_fall"]
        act_type = infer_activity_type(v_path, gt_fall)

        tracker_state = {}
        detected_fall_frames: List[int] = []
        f_idx = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            f_idx += 1

            # Subsample frames (e.g. stride 2 = analyse every other frame, matching ~12-15 FPS)
            if f_idx % sample_stride != 0:
                continue

            ts_sec = f_idx / fps
            events, _ = detect_falls_with_pose(
                frame, ts_sec=ts_sec, tracker_state=tracker_state,
                source_tag=f"Le2i_{room}", frame_idx=f_idx
            )
            if any(e.threat_type == "fall_detected" for e in events):
                detected_fall_frames.append(f_idx)

        cap.release()

        # Evaluate Video Result
        has_detection = len(detected_fall_frames) > 0
        if gt_fall:
            # Check if detection occurred in or near the fall window (buffer of 50 frames ~ 2s)
            f_start = annot.get("fall_start", 0)
            f_end = annot.get("fall_end", 0)
            valid_window_detection = any((f_start - 25) <= d <= (f_end + 60) for d in detected_fall_frames)

            if valid_window_detection or (has_detection and f_start == 0):
                tp += 1
                first_d = min(detected_fall_frames)
                latency = max(0.0, (first_d - f_start) / fps) if f_start > 0 else 0.0
                latencies_sec.append(latency)
                outcome = "TP (Fall Confirmed)"
            else:
                fn += 1
                outcome = "FN (Fall Missed)"
        else:
            if has_detection:
                fp += 1
                outcome = "FP (False Alarm)"
                activity_breakdown[act_type]["fp"] += 1
            else:
                tn += 1
                outcome = "TN (Clean / Normal)"
            activity_breakdown[act_type]["total"] += 1

        v_summary = {
            "video": v_path.name,
            "room": room,
            "ground_truth_fall": gt_fall,
            "activity_type": act_type,
            "detected": has_detection,
            "detection_frames": detected_fall_frames,
            "outcome": outcome,
        }
        video_reports.append(v_summary)

        print(f"  [{v_idx:2d}/{len(pairs)}] {room:12s} | {v_path.name:20s} | GT Fall: {str(gt_fall):5s} | Outcome: {outcome}")

    # 4. Compute Metrics
    total_v = tp + fp + fn + tn
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / total_v if total_v > 0 else 0.0
    avg_latency = sum(latencies_sec) / len(latencies_sec) if latencies_sec else 0.0

    print("\n" + "=" * 76)
    print(" LE2I FALL DETECTION BENCHMARK RESULTS SUMMARY ")
    print("=" * 76)
    print(f"Total Video Clips Evaluated : {total_v}")
    print(f"True Positives (TP)         : {tp:5d}  (Real falls accurately detected)")
    print(f"False Positives (FP)        : {fp:5d}  (Normal activity misclassified as fall)")
    print(f"False Negatives (FN)        : {fn:5d}  (Real falls missed)")
    print(f"True Negatives (TN)         : {tn:5d}  (Normal activity correctly ignored)")
    print("-" * 76)
    print(f"Sensitivity (Recall)        : {recall * 100:6.2f}%")
    print(f"Specificity (ADL Rejection) : {specificity * 100:6.2f}%")
    print(f"Precision                   : {precision * 100:6.2f}%")
    print(f"F1-Score                    : {f1 * 100:6.2f}%")
    print(f"Overall Classification Acc  : {accuracy * 100:6.2f}%")
    print(f"Average Detection Latency   : {avg_latency:.2f} seconds from fall start")
    print("-" * 76)
    print("Normal Activity Specificity Breakdown:")
    for act, data in activity_breakdown.items():
        if data["total"] > 0:
            spec = (1.0 - data["fp"] / data["total"]) * 100
            print(f"  • {act:12s}: {spec:5.1f}% clean ({data['total'] - data['fp']}/{data['total']} correct)")
    print("=" * 76)

    results_summary = {
        "dataset": "Le2i Fall Dataset",
        "dataset_path": str(dataset_dir),
        "total_videos": total_v,
        "sample_stride": sample_stride,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "sensitivity_recall": round(recall, 4),
        "specificity": round(specificity, 4),
        "precision": round(precision, 4),
        "f1_score": round(f1, 4),
        "accuracy": round(accuracy, 4),
        "avg_latency_sec": round(avg_latency, 2),
        "activity_breakdown": activity_breakdown,
        "videos": video_reports,
    }

    # Save output to data/benchmarks without touching watchnet.db
    out_dir = PROJECT_ROOT / "data" / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "fall_le2i_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results_summary, f, indent=2)
    print(f"[REPORT SAVED] Benchmark results written to: {out_file.relative_to(PROJECT_ROOT)}")

    return results_summary


def run_local_baseline_evaluation(sample_stride: int) -> Dict[str, any]:
    """
    Dry-run test using existing verified repository clips when Le2i directory is empty.
    Reports actual measured figures only.
    """
    print("\n--- BASELINE REPOSITORY CLIPS EVALUATION ---", flush=True)
    clips = {
        "pos_fall.mp4": (PROJECT_ROOT / "data" / "test_clips" / "pos_fall.mp4", True, "fall"),
        "people_benchmark.mp4": (PROJECT_ROOT / "data" / "test_clips" / "people_detection_benchmark.mp4", False, "walking"),
        "upload_81f2.mp4": (PROJECT_ROOT / "data" / "uploads" / "81f2cb9f4d8d447c8e59e30428c66a7c.mp4", False, "traffic_road"),
    }

    results = {}
    for name, (path, is_fall, act) in clips.items():
        if not path.exists():
            continue
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        eff_stride = max(sample_stride, total_f // 25)
        frames = 0
        fall_events = 0
        t_state = {}
        f_idx = 0
        while cap.isOpened() and frames < 30:
            ret, frame = cap.read()
            if not ret:
                break
            f_idx += 1
            if f_idx % eff_stride != 0:
                continue
            frames += 1
            evs, _ = detect_falls_with_pose(frame, ts_sec=f_idx / fps, tracker_state=t_state, source_tag="Benchmark", frame_idx=f_idx)
            if any(e.threat_type == "fall_detected" for e in evs):
                fall_events += 1
        cap.release()
        results[name] = {"frames": frames, "fall_alerts": fall_events, "is_fall_ground_truth": is_fall, "activity": act}
        print(f"  {name:22s} | Activity: {act:12s} | Sampled Frames: {frames:3d} | Fall Alerts: {fall_events:2d} | Expected Fall: {is_fall}", flush=True)

    return {"status": "baseline_dry_run_completed", "results": results}

    return {"status": "baseline_dry_run_completed", "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="WatchNet Le2i Fall Benchmark")
    parser.add_argument("--dataset-dir", type=str, default="data/datasets/le2i", help="Path to Le2i dataset folder")
    parser.add_argument("--max-videos", type=int, default=50, help="Max videos to evaluate")
    parser.add_argument("--stride", type=int, default=2, help="Frame sample stride (2 = ~12.5 FPS)")
    args = parser.parse_args()

    run_benchmark(
        dataset_dir=PROJECT_ROOT / args.dataset_dir,
        max_videos=args.max_videos,
        sample_stride=args.stride,
    )
