"""
PlastiDetect — CSV to YOLO Format Converter
============================================
Converts the Kaggle Micro Plastic Dataset CSV annotations to YOLO format.

CSV Format (input):
  filename, width, height, class, xmin, ymin, xmax, ymax

YOLO Format (output per image .txt file):
  <class_id> <x_center> <y_center> <bbox_width> <bbox_height>
  (all values normalized 0-1 by image width/height)

Class mapping inferred from filename prefixes:
  a-- → 0: fiber
  b-- → 1: bead
  c-- → 2: fragment
  d-- → 3: debris
  f-- → 4: film
  (other) → 0: fiber  (fallback — treat unclassified as generic)

Usage:
  python src/data/csv_to_yolo.py --input C:/Users/nilka/Downloads/archive
"""

import os
import argparse
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import shutil


# ============================================================
# CLASS MAPPING — inferred from dataset filename prefixes
# ============================================================
PREFIX_TO_CLASS = {
    "a--": (0, "fiber"),
    "b--": (1, "bead"),
    "c--": (2, "fragment"),
    "d--": (3, "debris"),
    "f--": (4, "film"),
}
FALLBACK_CLASS = (0, "fiber")   # for unnumbered files like '177_jpg...'


def infer_class_from_filename(filename: str) -> tuple[int, str]:
    """Infer class ID and name from filename prefix convention."""
    for prefix, cls in PREFIX_TO_CLASS.items():
        if filename.startswith(prefix):
            return cls
    return FALLBACK_CLASS


def convert_bbox_to_yolo(xmin, ymin, xmax, ymax, img_w, img_h) -> tuple[float, float, float, float]:
    """Convert absolute bounding box [xmin,ymin,xmax,ymax] → YOLO normalized format."""
    x_center = ((xmin + xmax) / 2) / img_w
    y_center = ((ymin + ymax) / 2) / img_h
    width    = (xmax - xmin) / img_w
    height   = (ymax - ymin) / img_h
    return round(x_center, 6), round(y_center, 6), round(width, 6), round(height, 6)


def convert_split(csv_path: Path, images_src_dir: Path, images_dst_dir: Path, labels_dst_dir: Path):
    """
    Convert one split (train or val) from CSV to YOLO format.
    
    Args:
        csv_path: path to _annotations.csv
        images_src_dir: source folder containing images
        images_dst_dir: destination folder for images (YOLO structure)
        labels_dst_dir: destination folder for label .txt files
    """
    images_dst_dir.mkdir(parents=True, exist_ok=True)
    labels_dst_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    print(f"\n📄 Reading {csv_path}")
    print(f"   Total rows: {len(df)}")
    print(f"   Unique images: {df['filename'].nunique()}")
    print(f"   Columns: {list(df.columns)}")

    # Group by image filename
    stats = {"fiber": 0, "bead": 0, "fragment": 0, "debris": 0, "film": 0}
    converted = 0
    skipped = 0

    grouped = df.groupby("filename")
    for filename, group in tqdm(grouped, desc=f"Converting {images_src_dir.name}"):
        img_src = images_src_dir / filename
        img_dst = images_dst_dir / filename
        label_dst = labels_dst_dir / (Path(filename).stem + ".txt")

        # Skip if image file doesn't exist
        if not img_src.exists():
            skipped += 1
            continue

        # Copy image
        shutil.copy2(img_src, img_dst)

        # Write YOLO label file
        with open(label_dst, "w") as f:
            for _, row in group.iterrows():
                class_id, class_name = infer_class_from_filename(filename)
                img_w = int(row["width"])
                img_h = int(row["height"])
                xmin, ymin = int(row["xmin"]), int(row["ymin"])
                xmax, ymax = int(row["xmax"]), int(row["ymax"])

                # Clamp boxes to image bounds
                xmin = max(0, min(xmin, img_w))
                xmax = max(0, min(xmax, img_w))
                ymin = max(0, min(ymin, img_h))
                ymax = max(0, min(ymax, img_h))

                if xmax <= xmin or ymax <= ymin:
                    continue  # Skip degenerate boxes

                xc, yc, bw, bh = convert_bbox_to_yolo(xmin, ymin, xmax, ymax, img_w, img_h)
                f.write(f"{class_id} {xc} {yc} {bw} {bh}\n")
                stats[class_name] += 1

        converted += 1

    print(f"\n✅ Converted {converted} images | Skipped {skipped}")
    print(f"   Class distribution: {stats}")
    return stats


def run(input_dir: str, output_dir: str):
    """Main conversion pipeline."""
    input_dir  = Path(input_dir)
    output_dir = Path(output_dir)

    splits = {
        "train": (
            input_dir / "train" / "_annotations.csv",
            input_dir / "train",
        ),
        "val": (
            input_dir / "valid" / "_annotations.csv",
            input_dir / "valid",
        ),
    }

    print("=" * 60)
    print("  PlastiDetect -- CSV to YOLO Converter")
    print("=" * 60)
    print(f"  Input : {input_dir}")
    print(f"  Output: {output_dir}")
    print()

    all_stats = {}
    for split_name, (csv_path, images_src) in splits.items():
        if not csv_path.exists():
            print(f"⚠️  Skipping '{split_name}' — CSV not found at {csv_path}")
            continue

        images_dst = output_dir / "data" / "images" / split_name
        labels_dst = output_dir / "data" / "labels" / split_name

        stats = convert_split(csv_path, images_src, images_dst, labels_dst)
        all_stats[split_name] = stats

    # Print summary
    print("\n" + "=" * 60)
    print("  CONVERSION COMPLETE — SUMMARY")
    print("=" * 60)
    for split_name, stats in all_stats.items():
        total = sum(stats.values())
        print(f"\n  [{split_name.upper()}] Total annotations: {total}")
        for cls, count in stats.items():
            pct = (count / total * 100) if total > 0 else 0
            bar = "█" * int(pct / 5)
            print(f"    {cls:<12} {count:>5}  {pct:>5.1f}%  {bar}")

    # Update microplastic.yaml with absolute path
    yaml_path = output_dir / "data" / "microplastic.yaml"
    if not yaml_path.exists():
        shutil.copy2(output_dir / "data" / "microplastic.yaml", yaml_path) if (output_dir / "data" / "microplastic.yaml").exists() else None

    print(f"\n🎯 YOLO dataset ready at: {output_dir / 'data'}")
    print(f"   Run training with:")
    print(f"   python src/model/train.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert CSV annotations to YOLO format")
    parser.add_argument(
        "--input",
        default=r"C:\Users\nilka\Downloads\archive",
        help="Path to Kaggle dataset root (contains train/ and valid/ folders)"
    )
    parser.add_argument(
        "--output",
        default=".",
        help="Path to PlastiDetect project root (default: current directory)"
    )
    args = parser.parse_args()
    run(args.input, args.output)
