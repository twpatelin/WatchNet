"""
WatchNet Dual Threat Benchmark: Fire and Smoke Detection
========================================================
Evaluates YOLO models on D-Fire images and video benchmark clips.
Computes independent precision, recall, F1, specificity, and confusion counts
for BOTH FIRE and SMOKE classes without modifying application state.

Classes:
  - Class 0: smoke
  - Class 1: fire

Usage:
  python scripts/benchmark_fire_dfire.py
  python scripts/benchmark_fire_dfire.py --model backend/models/fire_smoke_watchnet_candidate.pt
  python scripts/benchmark_fire_dfire.py --dataset-dir data/datasets/dfire --max-samples 1000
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

from ultralytics import YOLO


def parse_yolo_label_file(label_path: Path, fire_class_id: int = 1, smoke_class_id: int = 0) -> Dict[str, any]:
    """
    Parses a YOLO-format text annotation file (<class_id> <x_center> <y_center> <w> <h>).
    Returns whether fire or smoke is present, and list of bounding boxes.
    """
    has_fire = False
    has_smoke = False
    fire_boxes = []
    smoke_boxes = []

    if not label_path or not label_path.exists():
        return {"has_fire": False, "has_smoke": False, "fire_boxes": [], "smoke_boxes": []}

    try:
        with open(label_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls_id = int(float(parts[0]))
                    box = [float(p) for p in parts[1:5]]
                    if cls_id == fire_class_id:
                        has_fire = True
                        fire_boxes.append(box)
                    elif cls_id == smoke_class_id:
                        has_smoke = True
                        smoke_boxes.append(box)
    except Exception as exc:
        pass

    return {
        "has_fire": has_fire,
        "has_smoke": has_smoke,
        "fire_boxes": fire_boxes,
        "smoke_boxes": smoke_boxes,
    }


def find_dfire_image_pairs(dataset_dir: Path) -> List[Tuple[Path, Optional[Path]]]:
    """
    Scans dataset directory for test/val image files and their matching .txt annotation files.
    Prefers 'test' split if available, otherwise 'val', then flat.
    """
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    candidate_img_dirs = [
        dataset_dir / "test" / "images",
        dataset_dir / "images" / "test",
        dataset_dir / "val" / "images",
        dataset_dir / "images" / "val",
        dataset_dir / "images",
        dataset_dir,
    ]

    img_dir_found = None
    for d in candidate_img_dirs:
        if d.is_dir() and any(f.suffix.lower() in valid_exts for f in d.iterdir() if f.is_file()):
            img_dir_found = d
            break

    if not img_dir_found:
        return []

    pairs: List[Tuple[Path, Optional[Path]]] = []
    for img_path in sorted(img_dir_found.glob("*.*")):
        if img_path.suffix.lower() not in valid_exts:
            continue

        stem = img_path.stem
        candidate_label_paths = [
            img_path.parent.parent / "labels" / img_path.parent.name / f"{stem}.txt",
            img_path.parent.parent / "labels" / f"{stem}.txt",
            dataset_dir / "test" / "labels" / f"{stem}.txt",
            dataset_dir / "labels" / "test" / f"{stem}.txt",
            dataset_dir / "val" / "labels" / f"{stem}.txt",
            dataset_dir / "labels" / "val" / f"{stem}.txt",
            img_path.parent / f"{stem}.txt",
        ]

        label_file = None
        for lbl_p in candidate_label_paths:
            if lbl_p.is_file():
                label_file = lbl_p
                break

        pairs.append((img_path, label_file))

    return pairs


def calculate_metrics(tp: int, fp: int, fn: int, tn: int) -> Dict[str, float]:
    total = tp + fp + fn + tn
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = (2 * p * r) / (p + r) if (p + r) > 0 else 0.0
    acc = (tp + tn) / total if total > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "specificity": round(spec, 4),
        "f1_score": round(f1, 4),
        "accuracy": round(acc, 4),
        "false_alarm_rate": round(fpr, 4),
    }


def run_benchmark(
    model_path: Path,
    dataset_dir: Path,
    max_samples: int = 1000,
    conf_thresh: float = 0.50
) -> Dict[str, any]:
    print("=" * 76)
    print(" WATCHNET FIRE & SMOKE INDEPENDENT EVALUATION BENCHMARK ")
    print("=" * 76)
    print(f"Model Under Test : {model_path.resolve()}")
    print(f"Dataset Path     : {dataset_dir.resolve()}")

    if not model_path.exists():
        print(f"[ERROR] Model file not found: {model_path}")
        return {}

    try:
        model = YOLO(str(model_path))
        print(f"Model Classes    : {model.names}")
        print(f"Confidence Thresh: {conf_thresh:.2f}")
    except Exception as exc:
        print(f"[ERROR] Failed to load YOLO model: {exc}")
        return {}

    pairs = find_dfire_image_pairs(dataset_dir)
    if not pairs:
        print("\n" + "!" * 76)
        print(" [DATASET NOT FOUND] No D-Fire image files were found in:")
        print(f"   {dataset_dir.resolve()}")
        print("!" * 76)
        print("\nTo evaluate on the D-Fire dataset:")
        print("  1. Download D-Fire images from:")
        print("     https://www.kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo")
        print(f"  2. Extract to: {dataset_dir.resolve()}")
        print("  3. Run: python scripts/benchmark_fire_dfire.py")
        print("\nRunning demonstration benchmark on repository video clips instead...")
        return run_local_baseline_evaluation(model, model_path.stem, conf_thresh)

    total_available = len(pairs)
    if max_samples and max_samples < total_available:
        pairs = pairs[:max_samples]

    print(f"\nEvaluating {len(pairs)} test images (out of {total_available} available)...")

    # Fire counters
    fire_tp = 0
    fire_fp = 0
    fire_fn = 0
    fire_tn = 0

    # Smoke counters
    smoke_tp = 0
    smoke_fp = 0
    smoke_fn = 0
    smoke_tn = 0

    # Specific category counters
    fire_only_correct = 0
    fire_only_total = 0
    smoke_only_correct = 0
    smoke_only_total = 0
    both_correct = 0
    both_total = 0
    bg_clean = 0
    bg_total = 0

    fire_confs: List[float] = []
    smoke_confs: List[float] = []

    for idx, (img_p, lbl_p) in enumerate(pairs, 1):
        img_bgr = cv2.imread(str(img_p))
        if img_bgr is None:
            continue

        gt = parse_yolo_label_file(lbl_p)
        gt_fire = gt["has_fire"]
        gt_smoke = gt["has_smoke"]

        # Run inference
        results = model.predict(img_bgr, conf=conf_thresh, verbose=False)
        pred_fire = False
        pred_smoke = False

        if results and results[0].boxes is not None:
            for box in results[0].boxes:
                c_id = int(box.cls[0])
                c_conf = float(box.conf[0])
                label_name = model.names.get(c_id, "").lower()

                if "fire" in label_name:
                    pred_fire = True
                    fire_confs.append(c_conf)
                elif "smoke" in label_name:
                    pred_smoke = True
                    smoke_confs.append(c_conf)

        # Update Fire metrics
        if gt_fire:
            if pred_fire:
                fire_tp += 1
            else:
                fire_fn += 1
        else:
            if pred_fire:
                fire_fp += 1
            else:
                fire_tn += 1

        # Update Smoke metrics
        if gt_smoke:
            if pred_smoke:
                smoke_tp += 1
            else:
                smoke_fn += 1
        else:
            if pred_smoke:
                smoke_fp += 1
            else:
                smoke_tn += 1

        # Sub-category tracking
        if gt_fire and not gt_smoke:
            fire_only_total += 1
            if pred_fire and not pred_smoke:
                fire_only_correct += 1
        elif gt_smoke and not gt_fire:
            smoke_only_total += 1
            if pred_smoke and not pred_fire:
                smoke_only_correct += 1
        elif gt_fire and gt_smoke:
            both_total += 1
            if pred_fire and pred_smoke:
                both_correct += 1
        else:
            bg_total += 1
            if not pred_fire and not pred_smoke:
                bg_clean += 1

        if idx % 100 == 0 or idx == len(pairs):
            print(f"  Processed {idx:4d}/{len(pairs)} | Fire TP:{fire_tp} FP:{fire_fp} FN:{fire_fn} | "
                  f"Smoke TP:{smoke_tp} FP:{smoke_fp} FN:{smoke_fn}")

    fire_metrics = calculate_metrics(fire_tp, fire_fp, fire_fn, fire_tn)
    smoke_metrics = calculate_metrics(smoke_tp, smoke_fp, smoke_fn, smoke_tn)

    print("\n" + "=" * 76)
    print(" INDEPENDENT EVALUATION METRICS SUMMARY ")
    print("=" * 76)
    print(f"Evaluated Test Images : {len(pairs)}")
    print("-" * 76)
    print(f"FIRE DETECTION:")
    print(f"  TP: {fire_tp:4d} | FP: {fire_fp:4d} | FN: {fire_fn:4d} | TN: {fire_tn:4d}")
    print(f"  Precision       : {fire_metrics['precision'] * 100:6.2f}%")
    print(f"  Recall          : {fire_metrics['recall'] * 100:6.2f}%")
    print(f"  Specificity     : {fire_metrics['specificity'] * 100:6.2f}%")
    print(f"  F1-Score        : {fire_metrics['f1_score'] * 100:6.2f}%")
    print(f"  False Alarm Rate: {fire_metrics['false_alarm_rate'] * 100:6.2f}%")
    print(f"  Avg Confidence  : {sum(fire_confs) / len(fire_confs) * 100 if fire_confs else 0.0:6.2f}%")
    print("-" * 76)
    print(f"SMOKE DETECTION:")
    print(f"  TP: {smoke_tp:4d} | FP: {smoke_fp:4d} | FN: {smoke_fn:4d} | TN: {smoke_tn:4d}")
    print(f"  Precision       : {smoke_metrics['precision'] * 100:6.2f}%")
    print(f"  Recall          : {smoke_metrics['recall'] * 100:6.2f}%")
    print(f"  Specificity     : {smoke_metrics['specificity'] * 100:6.2f}%")
    print(f"  F1-Score        : {smoke_metrics['f1_score'] * 100:6.2f}%")
    print(f"  False Alarm Rate: {smoke_metrics['false_alarm_rate'] * 100:6.2f}%")
    print(f"  Avg Confidence  : {sum(smoke_confs) / len(smoke_confs) * 100 if smoke_confs else 0.0:6.2f}%")
    print("-" * 76)
    print(f"SUB-SCENE ANALYSIS:")
    print(f"  Pure Fire Scenes  : {fire_only_correct}/{fire_only_total} accurately recognized")
    print(f"  Pure Smoke Scenes : {smoke_only_correct}/{smoke_only_total} accurately recognized")
    print(f"  Combined Scenes   : {both_correct}/{both_total} both fire & smoke detected")
    print(f"  Negative Scenes   : {bg_clean}/{bg_total} zero false alarm frames")
    print("=" * 76)

    # Run repository test clips evaluation as well
    clip_results = run_local_baseline_evaluation(model, model_path.stem, conf_thresh)

    final_report = {
        "model_name": model_path.name,
        "model_path": str(model_path.resolve()),
        "dataset_path": str(dataset_dir.resolve()),
        "total_test_images": len(pairs),
        "conf_thresh": conf_thresh,
        "fire_metrics": fire_metrics,
        "smoke_metrics": smoke_metrics,
        "sub_scenes": {
            "fire_only_correct": fire_only_correct,
            "fire_only_total": fire_only_total,
            "smoke_only_correct": smoke_only_correct,
            "smoke_only_total": smoke_only_total,
            "both_correct": both_correct,
            "both_total": both_total,
            "negative_clean": bg_clean,
            "negative_total": bg_total,
        },
        "repository_clips": clip_results.get("results", {}),
    }

    out_dir = PROJECT_ROOT / "data" / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_file = out_dir / f"benchmark_results_{model_path.stem}.json"
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2)

    print(f"\n[BENCHMARK SAVED] Report written to: {report_file.resolve()}\n")
    return final_report


def run_local_baseline_evaluation(model, model_stem: str, conf_thresh: float) -> Dict[str, any]:
    """
    Evaluates both Fire and Smoke detection on repository benchmark clips.
    """
    print("\n--- REPOSITORY VIDEO BENCHMARK CLIPS EVALUATION ---")
    clips = {
        "pos_fire.mp4": {
            "path": PROJECT_ROOT / "data" / "test_clips" / "pos_fire.mp4",
            "expected_fire": True,
            "expected_smoke": False,
        },
        "pos_smoke_dfire.mp4": {
            "path": PROJECT_ROOT / "data" / "test_clips" / "pos_smoke_dfire.mp4",
            "expected_fire": False,
            "expected_smoke": True,
        },
        "people_benchmark.mp4": {
            "path": PROJECT_ROOT / "data" / "test_clips" / "people_detection_benchmark.mp4",
            "expected_fire": False,
            "expected_smoke": False,
        },
    }

    results = {}
    for name, info in clips.items():
        p = info["path"]
        if not p.exists():
            continue

        cap = cv2.VideoCapture(str(p))
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        step = max(1, total_f // 25)

        sampled = 0
        fire_hits = 0
        smoke_hits = 0
        f_confs = []
        s_confs = []
        f_idx = 0

        while cap.isOpened() and sampled < 30:
            ret, frame = cap.read()
            if not ret:
                break
            if f_idx % step == 0:
                sampled += 1
                res = model.predict(frame, conf=conf_thresh, verbose=False)[0]
                has_f = False
                has_s = False
                for b in res.boxes:
                    c_id = int(b.cls[0])
                    conf = float(b.conf[0])
                    lbl = model.names.get(c_id, "").lower()
                    if "fire" in lbl:
                        has_f = True
                        f_confs.append(conf)
                    elif "smoke" in lbl:
                        has_s = True
                        s_confs.append(conf)
                if has_f:
                    fire_hits += 1
                if has_s:
                    smoke_hits += 1
            f_idx += 1
        cap.release()

        avg_fc = sum(f_confs) / len(f_confs) if f_confs else 0.0
        avg_sc = sum(s_confs) / len(s_confs) if s_confs else 0.0

        results[name] = {
            "frames_sampled": sampled,
            "fire_hits": fire_hits,
            "avg_fire_conf": round(avg_fc, 4),
            "smoke_hits": smoke_hits,
            "avg_smoke_conf": round(avg_sc, 4),
            "expected_fire": info["expected_fire"],
            "expected_smoke": info["expected_smoke"],
        }
        print(f"  {name:22s} | Sampled: {sampled:2d} | "
              f"Fire: {fire_hits:2d}/{sampled:2d} (Conf: {avg_fc * 100:5.1f}%, Exp: {str(info['expected_fire']):5s}) | "
              f"Smoke: {smoke_hits:2d}/{sampled:2d} (Conf: {avg_sc * 100:5.1f}%, Exp: {str(info['expected_smoke']):5s})")

    return {"status": "completed", "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="WatchNet Dual Fire & Smoke Benchmark")
    parser.add_argument("--model", type=str, default="backend/models/fire_smoke_yolov8n.pt", help="Model path")
    parser.add_argument("--dataset-dir", type=str, default="data/datasets/dfire", help="D-Fire dataset folder")
    parser.add_argument("--max-samples", type=int, default=1000, help="Max test images to evaluate")
    parser.add_argument("--conf", type=float, default=0.50, help="Confidence threshold")
    args = parser.parse_args()

    m_path = PROJECT_ROOT / args.model
    d_path = PROJECT_ROOT / args.dataset_dir

    run_benchmark(
        model_path=m_path,
        dataset_dir=d_path,
        max_samples=args.max_samples,
        conf_thresh=args.conf,
    )
