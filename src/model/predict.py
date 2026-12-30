"""
PlastiDetect — Inference & Prediction Script
=============================================
Run detection on images, folders, or video files.
Outputs annotated images + particle count CSV.

Usage:
  python src/model/predict.py --source data/images/val
  python src/model/predict.py --source path/to/image.jpg
  python src/model/predict.py --source path/to/folder --save-csv
  python src/model/predict.py --source 0              # Webcam
"""

import argparse
import csv
import json
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLASS_NAMES  = ["fiber", "bead", "fragment", "debris", "film"]

# Class colors: BGR for OpenCV
CLASS_COLORS = {
    "fiber":    (107, 107, 255),  # Coral red (BGR)
    "bead":     (196, 205, 78),   # Turquoise
    "fragment": (109, 230, 255),  # Yellow
    "debris":   (255, 125, 199),  # Purple
    "film":     (119, 203, 107),  # Green
}


def find_best_weights() -> Path:
    runs = list((PROJECT_ROOT / "runs").rglob("best.pt"))
    if not runs:
        raise FileNotFoundError("No model found! Train first: python src/model/train.py")
    return max(runs, key=lambda p: p.stat().st_mtime)


def count_particles(detections) -> dict:
    """Count detected particles by class."""
    counts = {cls: 0 for cls in CLASS_NAMES}
    for box in detections:
        cls_id = int(box.cls[0])
        if cls_id < len(CLASS_NAMES):
            counts[CLASS_NAMES[cls_id]] += 1
    counts["total"] = sum(v for k, v in counts.items() if k != "total")
    return counts


def run_prediction(
    source: str,
    weights: Path,
    conf: float = 0.25,
    iou:  float = 0.45,
    save_annotated: bool = True,
    save_csv: bool = False,
    output_dir: Path = None,
) -> list[dict]:
    """
    Run inference on source images/folder.
    Returns list of per-image result dicts.
    """
    if output_dir is None:
        output_dir = PROJECT_ROOT / "predictions" / datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n🔍 PlastiDetect — Running Inference")
    print(f"   Model : {weights.name}")
    print(f"   Source: {source}")
    print(f"   Conf  : {conf}  |  IoU: {iou}")
    print(f"   Output: {output_dir}\n")

    model = YOLO(str(weights))
    results_log = []

    results = model.predict(
        source=source,
        conf=conf,
        iou=iou,
        save=False,          # We'll handle saving manually
        stream=True,         # Memory-efficient for large datasets
        verbose=False,
    )

    for result in results:
        img_path = Path(str(result.path))
        counts   = count_particles(result.boxes)

        entry = {
            "image":    img_path.name,
            "path":     str(img_path),
            **{cls: counts[cls] for cls in CLASS_NAMES},
            "total":    counts["total"],
        }
        results_log.append(entry)

        # Print per-image counts
        print(f"  📸 {img_path.name:50s} | Total: {counts['total']:3d} | "
              f"fiber:{counts['fiber']} bead:{counts['bead']} "
              f"fragment:{counts['fragment']} debris:{counts['debris']} film:{counts['film']}")

        # Save annotated image
        if save_annotated:
            annotated = result.plot(
                conf=True,
                labels=True,
                line_width=2,
                font_size=0.5,
            )
            out_path = output_dir / img_path.name
            cv2.imwrite(str(out_path), annotated)

    # Save CSV report
    if save_csv and results_log:
        csv_path = output_dir / "particle_counts.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results_log[0].keys())
            writer.writeheader()
            writer.writerows(results_log)
        print(f"\n📋 Particle count CSV: {csv_path}")

    # Print summary
    if results_log:
        total_imgs = len(results_log)
        total_particles = sum(r["total"] for r in results_log)
        print(f"\n{'='*60}")
        print(f"  PREDICTION SUMMARY")
        print(f"{'='*60}")
        print(f"  Images analyzed : {total_imgs}")
        print(f"  Total particles : {total_particles}")
        print(f"  Avg per image   : {total_particles / total_imgs:.1f}")
        print(f"\n  By class:")
        for cls in CLASS_NAMES:
            count = sum(r[cls] for r in results_log)
            pct = count / total_particles * 100 if total_particles > 0 else 0
            print(f"    {cls:<12}: {count:>5}  ({pct:.1f}%)")

    if save_annotated:
        print(f"\n✅ Annotated images saved to: {output_dir}")

    return results_log


def main():
    parser = argparse.ArgumentParser(description="Run PlastiDetect inference")
    parser.add_argument("--source",   type=str, required=True, help="Image, folder, or video path")
    parser.add_argument("--weights",  type=str, default=None,  help="Path to model weights")
    parser.add_argument("--conf",     type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou",      type=float, default=0.45, help="IoU threshold")
    parser.add_argument("--save-csv", action="store_true", help="Save particle counts to CSV")
    parser.add_argument("--no-save",  action="store_true",  help="Don't save annotated images")
    parser.add_argument("--output",   type=str, default=None,  help="Output directory")
    args = parser.parse_args()

    weights = Path(args.weights) if args.weights else find_best_weights()
    output  = Path(args.output) if args.output else None

    run_prediction(
        source=args.source,
        weights=weights,
        conf=args.conf,
        iou=args.iou,
        save_annotated=not args.no_save,
        save_csv=args.save_csv,
        output_dir=output,
    )


if __name__ == "__main__":
    main()
