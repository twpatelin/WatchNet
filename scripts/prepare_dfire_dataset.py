"""
WatchNet D-Fire Dataset Validator and Preparer
==============================================
Validates, cleans, and configures the Kaggle D-Fire dataset for YOLOv8 training.

Classes:
  - Class 0: smoke
  - Class 1: fire

Requirements:
  - Validates image-label pairs and YOLO bounding box coordinates (0.0 - 1.0).
  - Identifies missing labels, corrupted images, and duplicates.
  - Preserves images containing smoke only, fire only, both, and negative images.
  - Generates standard `dfire.yaml` for YOLOv8 training.
  - Exports a detailed JSON statistical audit to `data/benchmarks/dfire_dataset_stats.json`.

Usage:
  python scripts/prepare_dfire_dataset.py
  python scripts/prepare_dfire_dataset.py --dataset-dir data/datasets/dfire
"""

import os
import sys
import glob
import json
import hashlib
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Set
import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def compute_file_hash(path: Path) -> str:
    """Computes SHA256 hash of a file for duplicate detection."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def detect_dataset_layout(root: Path) -> Tuple[str, Dict[str, Tuple[Path, Path]]]:
    """
    Detects directory layout.
    Returns layout type ('standard_yolo', 'nested_splits', 'flat', 'empty') and
    a mapping split -> (images_dir, labels_dir).
    """
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}

    # Pattern A: root / images / {train, val, test} & root / labels / {train, val, test}
    if (root / "images" / "train").is_dir() and any((root / "images" / "train").glob("*.*")):
        return "images_first", {
            "train": (root / "images" / "train", root / "labels" / "train"),
            "val": (root / "images" / "val", root / "labels" / "val"),
            "test": (root / "images" / "test", root / "labels" / "test"),
        }

    # Pattern B: root / {train, val, test} / images & root / {train, val, test} / labels
    if (root / "train" / "images").is_dir() and any((root / "train" / "images").glob("*.*")):
        return "split_first", {
            "train": (root / "train" / "images", root / "train" / "labels"),
            "val": (root / "val" / "images", root / "val" / "labels"),
            "test": (root / "test" / "images", root / "test" / "labels"),
        }

    # Pattern C: root / {train, test} / images (val missing)
    if (root / "train" / "images").is_dir() and not (root / "val" / "images").is_dir():
        return "needs_val_split", {
            "train": (root / "train" / "images", root / "train" / "labels"),
            "test": (root / "test" / "images", root / "test" / "labels"),
        }

    # Pattern D: flat images & labels
    if (root / "images").is_dir() and any((root / "images").glob("*.*")):
        return "flat", {
            "all": (root / "images", root / "labels"),
        }

    # Pattern E: direct in root
    img_files = [f for f in root.glob("*.*") if f.suffix.lower() in valid_exts]
    if img_files:
        return "flat_root", {
            "all": (root, root),
        }

    return "empty", {}


def validate_yolo_label(
    label_path: Path,
    expected_classes: Set[int] = {0, 1}
) -> Tuple[bool, List[str], Dict[str, any]]:
    """
    Validates a YOLO format annotation file: <class_id> <x_center> <y_center> <w> <h>.
    Returns (is_valid, error_list, stats_dict).
    """
    if not label_path.exists() or label_path.stat().st_size == 0:
        return True, [], {
            "has_smoke": False,
            "has_fire": False,
            "smoke_count": 0,
            "fire_count": 0,
            "is_background": True,
            "invalid_boxes": 0,
        }

    has_smoke = False
    has_fire = False
    smoke_count = 0
    fire_count = 0
    invalid_boxes = 0
    errors = []

    try:
        with open(label_path, "r", encoding="utf-8") as f:
            for line_no, raw_line in enumerate(f, 1):
                line = raw_line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 5:
                    errors.append(f"Line {line_no}: Expected 5 fields, got {len(parts)}")
                    invalid_boxes += 1
                    continue

                try:
                    cls_id = int(float(parts[0]))
                    xc, yc, w, h = [float(p) for p in parts[1:5]]
                except ValueError as ve:
                    errors.append(f"Line {line_no}: Float conversion error: {ve}")
                    invalid_boxes += 1
                    continue

                if cls_id not in expected_classes:
                    errors.append(f"Line {line_no}: Unexpected class ID {cls_id} (expected {expected_classes})")
                    invalid_boxes += 1
                    continue

                # Coordinate range validation
                if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                    # Minor boundary clipping check
                    if xc < 0 or xc > 1 or yc < 0 or yc > 1 or w <= 0 or h <= 0:
                        errors.append(f"Line {line_no}: Box coordinates out of [0, 1] range: {xc}, {yc}, {w}, {h}")
                        invalid_boxes += 1
                        continue

                if cls_id == 0:
                    has_smoke = True
                    smoke_count += 1
                elif cls_id == 1:
                    has_fire = True
                    fire_count += 1

    except Exception as exc:
        return False, [f"File read error: {exc}"], {"is_background": False}

    is_bg = (smoke_count == 0 and fire_count == 0)
    is_valid = (len(errors) == 0)

    return is_valid, errors, {
        "has_smoke": has_smoke,
        "has_fire": has_fire,
        "smoke_count": smoke_count,
        "fire_count": fire_count,
        "is_background": is_bg,
        "invalid_boxes": invalid_boxes,
    }


def audit_split(
    split_name: str,
    img_dir: Path,
    lbl_dir: Path,
    known_hashes: Dict[str, Path],
) -> Dict[str, any]:
    """Audits a single dataset split directory."""
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    img_paths = [p for p in img_dir.glob("*.*") if p.suffix.lower() in valid_exts]

    stats = {
        "split": split_name,
        "images_dir": str(img_dir),
        "labels_dir": str(lbl_dir),
        "total_images": len(img_paths),
        "smoke_only_images": 0,
        "fire_only_images": 0,
        "fire_and_smoke_images": 0,
        "background_images": 0,
        "total_smoke_boxes": 0,
        "total_fire_boxes": 0,
        "corrupted_images": 0,
        "duplicate_images": 0,
        "missing_label_files": 0,
        "invalid_labels": 0,
    }

    for img_p in img_paths:
        # 1. Verify image readability and dimensions
        try:
            im = cv2.imread(str(img_p))
            if im is None or im.size == 0:
                stats["corrupted_images"] += 1
                continue
        except Exception:
            stats["corrupted_images"] += 1
            continue

        # 2. Check duplicates via hash
        try:
            fhash = compute_file_hash(img_p)
            if fhash in known_hashes:
                stats["duplicate_images"] += 1
            else:
                known_hashes[fhash] = img_p
        except Exception:
            pass

        # 3. Verify corresponding label
        lbl_p = lbl_dir / f"{img_p.stem}.txt"
        if not lbl_p.exists():
            stats["missing_label_files"] += 1
            stats["background_images"] += 1
            continue

        is_val, errs, lstats = validate_yolo_label(lbl_p)
        if not is_val:
            stats["invalid_labels"] += 1

        stats["total_smoke_boxes"] += lstats.get("smoke_count", 0)
        stats["total_fire_boxes"] += lstats.get("fire_count", 0)

        s_present = lstats.get("has_smoke", False)
        f_present = lstats.get("has_fire", False)

        if s_present and f_present:
            stats["fire_and_smoke_images"] += 1
        elif s_present:
            stats["smoke_only_images"] += 1
        elif f_present:
            stats["fire_only_images"] += 1
        else:
            stats["background_images"] += 1

    return stats


def generate_dfire_yaml(dataset_dir: Path, layout: str, layout_map: Dict[str, Tuple[Path, Path]]) -> Path:
    """Generates standard YOLO dataset YAML configuration."""
    yaml_path = dataset_dir / "dfire.yaml"

    if layout == "images_first":
        train_rel = "images/train"
        val_rel = "images/val"
        test_rel = "images/test"
    elif layout == "split_first":
        train_rel = "train/images"
        val_rel = "val/images"
        test_rel = "test/images"
    else:
        train_rel = "images/train"
        val_rel = "images/val"
        test_rel = "images/test"

    yaml_content = f"""# WatchNet D-Fire Dataset Configuration
# Classes:
#   0: smoke
#   1: fire

path: {dataset_dir.resolve().as_posix()}
train: {train_rel}
val: {val_rel}
test: {test_rel}

nc: 2
names:
  0: smoke
  1: fire
"""
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_content)

    return yaml_path


def main():
    parser = argparse.ArgumentParser(description="Prepare and validate D-Fire dataset for WatchNet")
    parser.add_argument("--dataset-dir", type=str, default="data/datasets/dfire", help="Path to D-Fire directory")
    args = parser.parse_args()

    dataset_path = PROJECT_ROOT / args.dataset_dir
    print("=" * 76)
    print(" WATCHNET D-FIRE DATASET VALIDATION AND AUDIT ")
    print("=" * 76)
    print(f"Target Directory: {dataset_path.resolve()}\n")

    layout, layout_map = detect_dataset_layout(dataset_path)

    if layout == "empty":
        print("!" * 76)
        print(" [DATASET NOT PLACED YET] No image files detected in:")
        print(f"   {dataset_path.resolve()}")
        print("!" * 76)
        print("\nINSTRUCTIONS TO PROCEED:")
        print("  1. Download the D-Fire dataset from Kaggle:")
        print("     https://www.kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo")
        print("  2. Extract the archive into:")
        print(f"     {dataset_path.resolve()}")
        print("\n  Expected directory layout after extraction:")
        print("     data/datasets/dfire/")
        print("       |-- train/")
        print("       |   |-- images/")
        print("       |   +-- labels/")
        print("       |-- val/")
        print("       |   |-- images/")
        print("       |   +-- labels/")
        print("       +-- test/")
        print("           |-- images/")
        print("           +-- labels/")
        print("\n  3. Re-run this validation script:")
        print("     python scripts/prepare_dfire_dataset.py")
        print("=" * 76)
        return

    print(f"Detected Dataset Layout: {layout}")
    known_hashes: Dict[str, Path] = {}
    audit_results: Dict[str, any] = {"layout": layout, "splits": {}}

    grand_total_images = 0
    grand_total_smoke = 0
    grand_total_fire = 0

    for split_name, (img_d, lbl_d) in layout_map.items():
        if not img_d.is_dir():
            print(f"[WARN] Split directory {img_d} does not exist.")
            continue
        print(f"Auditing split '{split_name}' ({img_d.name})...")
        split_stats = audit_split(split_name, img_d, lbl_d, known_hashes)
        audit_results["splits"][split_name] = split_stats

        grand_total_images += split_stats["total_images"]
        grand_total_smoke += split_stats["total_smoke_boxes"]
        grand_total_fire += split_stats["total_fire_boxes"]

        print(f"  Images: {split_stats['total_images']} | Smoke-only: {split_stats['smoke_only_images']} | "
              f"Fire-only: {split_stats['fire_only_images']} | Both: {split_stats['fire_and_smoke_images']} | "
              f"Background: {split_stats['background_images']}")
        print(f"  Boxes: Smoke={split_stats['total_smoke_boxes']}, Fire={split_stats['total_fire_boxes']} | "
              f"Corrupt={split_stats['corrupted_images']}, Duplicates={split_stats['duplicate_images']}")

    # Generate dfire.yaml
    yaml_path = generate_dfire_yaml(dataset_path, layout, layout_map)
    audit_results["yaml_path"] = str(yaml_path)
    print(f"\n[CONFIG CREATED] Generated YOLO config at: {yaml_path.resolve()}")

    # Save summary report
    out_dir = PROJECT_ROOT / "data" / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_file = out_dir / "dfire_dataset_stats.json"
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(audit_results, f, indent=2)

    print(f"[AUDIT SAVED] Full statistical audit written to: {report_file.resolve()}")
    print("=" * 76)
    print(f"Total Validated Images: {grand_total_images}")
    print(f"Total Smoke Bounding Boxes: {grand_total_smoke}")
    print(f"Total Fire Bounding Boxes:  {grand_total_fire}")
    print("=" * 76)


if __name__ == "__main__":
    main()
