"""
PlastiDetect — Model Evaluation Script
======================================
Evaluates a trained YOLOv8 model on the validation set and generates
a detailed academic-style metrics report.

Usage:
  python src/model/evaluate.py                          # Evaluates best.pt
  python src/model/evaluate.py --weights path/to/best.pt
  python src/model/evaluate.py --save-report             # Save PDF/CSV report
"""

import argparse
import json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import seaborn as sns
import numpy as np
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_YAML    = PROJECT_ROOT / "data" / "microplastic.yaml"
REPORTS_DIR  = PROJECT_ROOT / "reports"
CLASS_NAMES  = ["fiber", "bead", "fragment", "debris", "film"]


def find_best_weights() -> Path:
    """Find the most recent best.pt in runs/."""
    runs = list((PROJECT_ROOT / "runs").rglob("best.pt"))
    if not runs:
        raise FileNotFoundError(
            "No trained model found! Run: python src/model/train.py first."
        )
    # Return most recently modified
    return max(runs, key=lambda p: p.stat().st_mtime)


def evaluate(weights: Path, save_report: bool = False, conf: float = 0.25, iou: float = 0.5):
    """Run validation and generate metrics."""
    print("\n" + "=" * 60)
    print("  PlastiDetect — Model Evaluation")
    print("=" * 60)
    print(f"  Model:   {weights}")
    print(f"  Data:    {DATA_YAML}")
    print(f"  Conf:    {conf}  |  IoU threshold: {iou}")
    print()

    model = YOLO(str(weights))

    # Run validation
    metrics = model.val(
        data=str(DATA_YAML),
        conf=conf,
        iou=iou,
        plots=True,
        save_json=True,
        verbose=True,
    )

    # ---- Print key metrics ----
    print("\n" + "=" * 60)
    print("  EVALUATION RESULTS")
    print("=" * 60)

    try:
        box = metrics.box
        print(f"\n  Overall Metrics:")
        print(f"    mAP50          : {box.map50:.4f}")
        print(f"    mAP50-95       : {box.map:.4f}")
        print(f"    Precision      : {box.mp:.4f}")
        print(f"    Recall         : {box.mr:.4f}")

        print(f"\n  Per-Class mAP50:")
        for i, cls_name in enumerate(CLASS_NAMES):
            if i < len(box.maps):
                print(f"    {cls_name:<12}: {box.maps[i]:.4f}")
    except Exception as e:
        print(f"  (Metrics summary unavailable: {e})")

    if save_report:
        _save_report(metrics, weights)

    return metrics


def _save_report(metrics, weights: Path):
    """Save CSV + matplotlib charts to reports/."""
    REPORTS_DIR.mkdir(exist_ok=True)
    print(f"\n📊 Saving evaluation report to {REPORTS_DIR}...")

    # Save metrics to CSV
    try:
        results_csv = weights.parent.parent / "results.csv"
        if results_csv.exists():
            df = pd.read_csv(results_csv)
            report_csv = REPORTS_DIR / "training_metrics.csv"
            df.to_csv(report_csv, index=False)
            print(f"   ✅ Training metrics → {report_csv}")

            # Plot learning curves
            fig, axes = plt.subplots(2, 3, figsize=(15, 8))
            fig.suptitle("PlastiDetect — Training Curves", fontsize=16, fontweight="bold")

            metric_pairs = [
                ("train/box_loss", "val/box_loss", "Box Loss"),
                ("train/cls_loss", "val/cls_loss", "Class Loss"),
                ("train/dfl_loss", "val/dfl_loss", "DFL Loss"),
                ("metrics/precision(B)", None, "Precision"),
                ("metrics/recall(B)", None, "Recall"),
                ("metrics/mAP50(B)", None, "mAP@50"),
            ]

            for ax, (train_col, val_col, title) in zip(axes.flatten(), metric_pairs):
                if train_col in df.columns:
                    ax.plot(df[train_col], label="Train", color="#FF6B6B", linewidth=2)
                if val_col and val_col in df.columns:
                    ax.plot(df[val_col], label="Val", color="#4ECDC4", linewidth=2)
                ax.set_title(title, fontweight="bold")
                ax.set_xlabel("Epoch")
                ax.legend()
                ax.grid(True, alpha=0.3)

            plt.tight_layout()
            curves_path = REPORTS_DIR / "training_curves.png"
            plt.savefig(curves_path, dpi=150, bbox_inches="tight")
            plt.close()
            print(f"   ✅ Training curves → {curves_path}")
    except Exception as e:
        print(f"   ⚠️  Could not save training curves: {e}")

    print(f"\n✅ Report saved to: {REPORTS_DIR}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate PlastiDetect model")
    parser.add_argument("--weights",     type=str, default=None, help="Path to best.pt weights")
    parser.add_argument("--conf",        type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou",         type=float, default=0.5,  help="IoU threshold for NMS")
    parser.add_argument("--save-report", action="store_true", help="Save PDF/CSV report")
    args = parser.parse_args()

    weights = Path(args.weights) if args.weights else find_best_weights()
    evaluate(weights, save_report=args.save_report, conf=args.conf, iou=args.iou)


if __name__ == "__main__":
    main()
