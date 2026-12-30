"""
PlastiDetect — Model Training Script
=====================================
Trains YOLOv8 on the microplastic dataset using the configuration
defined in configs/train_config.yaml.

Usage:
  python src/model/train.py                   # Use default config
  python src/model/train.py --epochs 100      # Override epochs
  python src/model/train.py --task segment    # Train segmentation model

Hardware Notes (RTX 3050 4GB):
  - batch=8, imgsz=640, half=True (FP16) is the sweet spot
  - If OOM: reduce to imgsz=416 or batch=4
"""

import argparse
import yaml
from pathlib import Path
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH  = PROJECT_ROOT / "configs" / "train_config.yaml"
DATA_YAML    = PROJECT_ROOT / "data" / "microplastic.yaml"


def load_config(config_path: Path) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def update_data_yaml_path(data_yaml: Path):
    """Ensure the data YAML uses absolute paths for YOLO."""
    with open(data_yaml, "r") as f:
        cfg = yaml.safe_load(f)

    # Set absolute path for dataset root
    cfg["path"] = str(PROJECT_ROOT)
    cfg["train"] = "data/images/train"
    cfg["val"]   = "data/images/val"

    with open(data_yaml, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)

    print(f"✅ Updated data YAML path → {PROJECT_ROOT}")


def train(args):
    """Run YOLOv8 training."""
    cfg = load_config(CONFIG_PATH)

    # CLI overrides
    if args.epochs:   cfg["epochs"]  = args.epochs
    if args.batch:    cfg["batch"]   = args.batch
    if args.imgsz:    cfg["imgsz"]   = args.imgsz
    if args.task:     cfg["task"]    = args.task
    if args.name:     cfg["name"]    = args.name
    if args.device is not None: cfg["device"] = args.device

    # Adjust model for task
    if cfg.get("task") == "segment":
        if not cfg["model"].endswith("-seg.pt"):
            cfg["model"] = cfg["model"].replace(".pt", "-seg.pt")
        cfg["project"] = "runs/segment"
        print("🔀 Switching to segmentation model:", cfg["model"])

    print("\n" + "=" * 60)
    print("  PlastiDetect — Training Configuration")
    print("=" * 60)
    for k, v in cfg.items():
        print(f"  {k:<20}: {v}")
    print("=" * 60 + "\n")

    # Update dataset YAML with correct absolute paths
    update_data_yaml_path(DATA_YAML)

    # Load model
    model_name = cfg.pop("model", "yolov8s.pt")
    task        = cfg.pop("task", "detect")
    data        = str(DATA_YAML)
    cfg.pop("data", None)   # Remove 'data' from cfg to avoid duplicate kwarg

    model = YOLO(model_name)

    print(f"\n🚀 Starting training: {model_name} | Task: {task}")
    print(f"   Dataset: {data}")
    print(f"   Epochs: {cfg.get('epochs')} | Batch: {cfg.get('batch')} | Image size: {cfg.get('imgsz')}")
    print(f"   Device: {cfg.get('device')} | FP16: {cfg.get('half')}\n")

    # Run training
    results = model.train(
        data=data,
        task=task,
        **cfg
    )

    print("\n" + "=" * 60)
    print("  ✅ TRAINING COMPLETE!")
    print("=" * 60)
    print(f"  Best model: {results.save_dir}/weights/best.pt")
    print(f"  Results:    {results.save_dir}/results.csv")
    print()
    print("  Next steps:")
    print("  1. Evaluate: python src/model/evaluate.py")
    print("  2. Predict:  python src/model/predict.py --source data/images/val")
    print("  3. Launch App: streamlit run src/app/app.py")

    return results


def main():
    parser = argparse.ArgumentParser(description="Train PlastiDetect YOLOv8 model")
    parser.add_argument("--epochs",  type=int,   default=None, help="Override epochs")
    parser.add_argument("--batch",   type=int,   default=None, help="Override batch size")
    parser.add_argument("--imgsz",   type=int,   default=None, help="Override image size (e.g. 416 if OOM)")
    parser.add_argument("--task",    type=str,   default=None, choices=["detect", "segment"])
    parser.add_argument("--name",    type=str,   default=None, help="Override run name")
    parser.add_argument("--device",  type=str,   default=None, help="Device: '0' (GPU) or 'cpu'")
    args = parser.parse_args()

    train(args)


if __name__ == "__main__":
    main()
