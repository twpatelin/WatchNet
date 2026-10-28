"""
WatchNet Fire YOLOv8 Fine-Tuning Script
=======================================
Trains or fine-tunes a separate candidate YOLOv8 model for FIRE detection
using the verified D-Fire dataset.

Guarantees:
  - NEVER overwrites the production model (backend/models/fire_smoke_yolov8n.pt).
  - Saves the resulting candidate model to:
      backend/models/watchnet_fire_candidate.pt
  - Does NOT fabricate metrics or start empty training if data is missing.
  - Automatically selects NVIDIA GPU (CUDA) if available, with CPU fallback.
  - Smoke detection has been removed from WatchNet; model focuses on FIRE classification.

Usage:
  python scripts/train_fire_smoke.py
  python scripts/train_fire_smoke.py --epochs 40 --batch 16 --imgsz 640
  python scripts/train_fire_smoke.py --device 0
"""

import os
import sys
import shutil
import json
import argparse
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO


def check_dataset_ready(yaml_path: Path) -> bool:
    """Verifies that dfire.yaml exists and contains valid paths with images."""
    if not yaml_path.exists():
        return False

    try:
        import yaml
        with open(yaml_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        base_p = Path(cfg.get("path", ""))
        train_rel = cfg.get("train", "")
        train_p = (base_p / train_rel) if not Path(train_rel).is_absolute() else Path(train_rel)

        if not train_p.is_dir():
            return False

        valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
        has_imgs = any(f.suffix.lower() in valid_exts for f in train_p.glob("*.*"))
        return has_imgs
    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser(description="WatchNet D-Fire Candidate Model Training")
    parser.add_argument("--data", type=str, default="data/datasets/dfire/dfire.yaml", help="Path to dfire.yaml")
    parser.add_argument("--base-model", type=str, default="backend/models/fire_smoke_yolov8n.pt", help="Starting weights")
    parser.add_argument("--candidate-output", type=str, default="backend/models/watchnet_fire_candidate.pt", help="Target output")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Image resolution")
    parser.add_argument("--device", type=str, default="auto", help="Device: 'auto', '0', 'cpu'")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    args = parser.parse_args()

    yaml_p = PROJECT_ROOT / args.data
    base_m_p = PROJECT_ROOT / args.base_model
    cand_out_p = PROJECT_ROOT / args.candidate_output

    print("=" * 76)
    print(" WATCHNET CANDIDATE FIRE & SMOKE MODEL TRAINING PIPELINE ")
    print("=" * 76)
    print(f"Base Model Weights: {base_m_p.resolve()}")
    print(f"Candidate Output  : {cand_out_p.resolve()}")
    print(f"Dataset Config    : {yaml_p.resolve()}")
    print(f"Target Epochs     : {args.epochs}")
    print(f"Batch Size        : {args.batch}")
    print(f"Resolution        : {args.imgsz}x{args.imgsz}")

    # 1. Dataset Verification
    if not check_dataset_ready(yaml_p):
        print("\n" + "!" * 76)
        print(" [DATASET NOT READY FOR TRAINING]")
        print(" Valid training images were not detected at:")
        print(f"   {yaml_p.resolve()}")
        print("!" * 76)
        print("\nTo train the candidate model:")
        print("  1. Download the D-Fire dataset from Kaggle:")
        print("     https://www.kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo")
        print(f"  2. Extract to: {PROJECT_ROOT / 'data' / 'datasets' / 'dfire'}")
        print("  3. Run validation and YAML generation:")
        print("     python scripts/prepare_dfire_dataset.py")
        print("  4. Then re-run this training script:")
        print("     python scripts/train_fire_smoke.py")
        print("=" * 76)
        return

    # 2. Hardware / Device Selection
    if args.device == "auto":
        device = "0" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    print(f"Compute Device    : {device} ({'GPU Acceleration' if device != 'cpu' else 'CPU Training'})")
    if device == "cpu":
        print("\n[NOTE] Training on CPU will take significantly longer.")
        print("       If your HP Victus has an NVIDIA GPU (RTX 2050), install PyTorch with CUDA:")
        print("       pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121")
        print("       Alternatively, you can run training on Google Colab GPU.\n")

    # 3. Base Model Verification
    if not base_m_p.exists():
        print(f"[WARN] Base model {base_m_p} not found. Falling back to yolov8n.pt")
        starting_weights = "yolov8n.pt"
    else:
        starting_weights = str(base_m_p.resolve())

    # Safety check: Never overwrite production model
    assert cand_out_p.resolve() != base_m_p.resolve(), "CRITICAL: Candidate output cannot be the production model file!"

    print(f"\nInitializing YOLO with starting weights: {starting_weights}...")
    model = YOLO(starting_weights)

    # 4. Execute Training
    runs_dir = PROJECT_ROOT / "data" / "training_runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    print("\nStarting model training...")
    try:
        results = model.train(
            data=str(yaml_p.resolve()),
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            device=device,
            patience=args.patience,
            project=str(runs_dir.resolve()),
            name="dfire_fire_smoke_candidate",
            exist_ok=True,
            save=True,
            plots=True,
            verbose=True,
        )
    except Exception as exc:
        print(f"\n[ERROR] Training interrupted or failed: {exc}")
        return

    # 5. Extract Best Checkpoint
    best_pt = runs_dir / "dfire_fire_smoke_candidate" / "weights" / "best.pt"
    if best_pt.exists():
        cand_out_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, cand_out_p)
        print("\n" + "=" * 76)
        print(f"[SUCCESS] Candidate model saved to: {cand_out_p.resolve()}")
        print(f"Production model remained 100% UNTOUCHED at: {base_m_p.resolve()}")
        print("=" * 76)

        # 6. Run Evaluation on Held-Out Test Set
        print("\nRunning post-training validation on test set...")
        val_results = model.val(data=str(yaml_p.resolve()), split="test", device=device)

        summary = {
            "candidate_model_path": str(cand_out_p.resolve()),
            "base_model_path": str(base_m_p.resolve()),
            "epochs": args.epochs,
            "batch": args.batch,
            "imgsz": args.imgsz,
            "device": device,
            "mAP50": round(float(val_results.box.map50), 4) if hasattr(val_results.box, "map50") else 0.0,
            "mAP50_95": round(float(val_results.box.map), 4) if hasattr(val_results.box, "map") else 0.0,
            "mp": round(float(val_results.box.mp), 4) if hasattr(val_results.box, "mp") else 0.0,
            "mr": round(float(val_results.box.mr), 4) if hasattr(val_results.box, "mr") else 0.0,
        }

        bench_dir = PROJECT_ROOT / "data" / "benchmarks"
        bench_dir.mkdir(parents=True, exist_ok=True)
        sum_p = bench_dir / "candidate_training_summary.json"
        with open(sum_p, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"[SUMMARY SAVED] Training summary written to: {sum_p.resolve()}")

    else:
        print(f"[WARN] Expected weights file not found at {best_pt}")


if __name__ == "__main__":
    main()
