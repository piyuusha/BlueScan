# PlastiDetect — Microplastic Detection with YOLOv8
# ===================================================

## Overview
**PlastiDetect** is a deep learning pipeline for automated detection,
classification, and counting of microplastic particles in microscope
images of water samples using YOLOv8.

### Classes Detected
| Class | Prefix | Description |
|-------|--------|-------------|
| `fiber` | `a--` | Long, thread-like plastic fibers |
| `bead` | `b--` | Spherical/round microbeads |
| `fragment` | `c--` | Irregular broken pieces |
| `debris` | `d--` | Mixed clustered debris |
| `film` | `f--` | Thin, flat, translucent plastic |

---

## Project Structure
```
PlastiDetect/
├── data/
│   ├── images/train/          ← Training images (auto-populated)
│   ├── images/val/            ← Validation images (auto-populated)
│   ├── labels/train/          ← YOLO .txt label files
│   ├── labels/val/
│   └── microplastic.yaml      ← YOLO dataset config
│
├── src/
│   ├── data/
│   │   └── csv_to_yolo.py     ← Convert Kaggle CSV → YOLO format
│   ├── model/
│   │   ├── train.py           ← YOLOv8 training
│   │   ├── evaluate.py        ← Metrics & evaluation
│   │   └── predict.py         ← Inference + particle counting
│   ├── utils/
│   │   └── counter.py         ← Particle counting logic
│   └── app/
│       └── app.py             ← Streamlit dashboard
│
├── configs/
│   └── train_config.yaml      ← Training hyperparameters
├── runs/                      ← Auto-generated training outputs
├── reports/                   ← Evaluation reports
├── requirements.txt
└── README.md
```

---

## Setup & Installation

### 1. Install PyTorch with CUDA (RTX 3050)
```bash
# CUDA 11.8 (recommended for RTX 3050)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### 2. Install project dependencies
```bash
pip install -r requirements.txt
```

### 3. Verify GPU
```python
import torch
print(torch.cuda.is_available())        # Should print: True
print(torch.cuda.get_device_name(0))    # Should print: NVIDIA GeForce RTX 3050
```

---

## Workflow

### Step 1 — Convert Annotations (CSV → YOLO)
```bash
python src/data/csv_to_yolo.py --input "C:\Users\nilka\Downloads\archive" --output .
```
This converts the Kaggle CSV annotations to YOLO format and copies images into
the `data/` directory. Classes are inferred from filename prefixes.

### Step 2 — Train the Model
```bash
python src/model/train.py
```
Trains `yolov8s` for 150 epochs with FP16 on your RTX 3050.
Expected time: ~2–4 hours depending on dataset size.

**Override options:**
```bash
python src/model/train.py --epochs 50 --batch 4    # Quick test run
python src/model/train.py --imgsz 416              # Lower VRAM usage
python src/model/train.py --task segment           # Instance segmentation mode
```

### Step 3 — Evaluate
```bash
python src/model/evaluate.py --save-report
```
Generates mAP50, mAP50-95, per-class precision/recall, and training curves.

### Step 4 — Run Inference
```bash
# On a folder of test images
python src/model/predict.py --source data/images/val --save-csv

# On a single image
python src/model/predict.py --source path/to/image.jpg
```

### Step 5 — Launch Dashboard
```bash
streamlit run src/app/app.py
```
Open http://localhost:8501 in your browser.

---

## Expected Results (YOLOv8s on this dataset)

| Metric | Expected Range |
|--------|---------------|
| mAP50 | 0.60 – 0.80 |
| mAP50-95 | 0.40 – 0.60 |
| Precision | 0.70 – 0.85 |
| Recall | 0.65 – 0.80 |

> Results depend heavily on annotation quality. Fiber class typically has the lowest recall.

---

## Hardware Notes (RTX 3050 4GB)
- Batch size 8 + imgsz 640 + FP16 ≈ ~3.2GB VRAM ✅
- If you see `CUDA out of memory`: reduce `batch` to 4 or `imgsz` to 416
- `cache: true` uses ~2GB of your 16GB RAM to speed up data loading

---

## Citation / References
- Ultralytics YOLOv8: https://docs.ultralytics.com
- Dataset: Micro Plastic Dataset (Kaggle)
- Jocher, G. et al. (2023). Ultralytics YOLOv8. https://github.com/ultralytics/ultralytics
