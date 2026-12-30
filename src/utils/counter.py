"""
PlastiDetect — Particle Counter Utility
========================================
Provides particle counting analytics from YOLO detection results.
Used by both the inference script and the Streamlit dashboard.
"""

from collections import defaultdict
from dataclasses import dataclass, field
import numpy as np


CLASS_NAMES = ["fiber", "bead", "fragment", "debris", "film"]

CLASS_COLORS_HEX = {
    "fiber":    "#FF6B6B",
    "bead":     "#4ECDC4",
    "fragment": "#FFE66D",
    "debris":   "#C77DFF",
    "film":     "#6BCB77",
}


@dataclass
class ParticleCount:
    """Particle count results for a single image."""
    image_name: str = ""
    fiber:    int = 0
    bead:     int = 0
    fragment: int = 0
    debris:   int = 0
    film:     int = 0
    total:    int = 0
    confidences: list[float] = field(default_factory=list)
    bbox_areas: list[float] = field(default_factory=list)   # normalized pixel areas

    def to_dict(self) -> dict:
        return {
            "image":    self.image_name,
            "fiber":    self.fiber,
            "bead":     self.bead,
            "fragment": self.fragment,
            "debris":   self.debris,
            "film":     self.film,
            "total":    self.total,
            "avg_conf": round(float(np.mean(self.confidences)), 4) if self.confidences else 0.0,
        }


def count_from_yolo_result(result, image_name: str = "") -> ParticleCount:
    """
    Extract particle counts from a YOLOv8 result object.
    
    Args:
        result: ultralytics YOLO prediction result
        image_name: name of the image file

    Returns:
        ParticleCount dataclass
    """
    pc = ParticleCount(image_name=image_name)

    if result.boxes is None or len(result.boxes) == 0:
        return pc

    for box in result.boxes:
        cls_id = int(box.cls[0].item())
        conf   = float(box.conf[0].item())
        xyxy   = box.xyxy[0].cpu().numpy()

        # Compute area (normalized by image area)
        img_h, img_w = result.orig_shape
        area = ((xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1])) / (img_w * img_h)

        pc.confidences.append(conf)
        pc.bbox_areas.append(area)
        pc.total += 1

        if cls_id == 0:   pc.fiber    += 1
        elif cls_id == 1: pc.bead     += 1
        elif cls_id == 2: pc.fragment += 1
        elif cls_id == 3: pc.debris   += 1
        elif cls_id == 4: pc.film     += 1

    return pc


def aggregate_counts(counts: list[ParticleCount]) -> dict:
    """
    Aggregate particle counts across multiple images.

    Returns a dict with:
      - totals per class
      - averages per image
      - size distribution stats
      - confidence stats
    """
    if not counts:
        return {}

    agg = defaultdict(int)
    all_confs  = []
    all_areas  = []

    for pc in counts:
        agg["fiber"]    += pc.fiber
        agg["bead"]     += pc.bead
        agg["fragment"] += pc.fragment
        agg["debris"]   += pc.debris
        agg["film"]     += pc.film
        agg["total"]    += pc.total
        all_confs.extend(pc.confidences)
        all_areas.extend(pc.bbox_areas)

    n_images = len(counts)
    return {
        "n_images":      n_images,
        "totals":        dict(agg),
        "avg_per_image": {k: round(v / n_images, 2) for k, v in agg.items()},
        "avg_confidence": round(float(np.mean(all_confs)), 4) if all_confs else 0.0,
        "size_stats": {
            "mean_area_pct": round(float(np.mean(all_areas)) * 100, 3) if all_areas else 0,
            "median_area_pct": round(float(np.median(all_areas)) * 100, 3) if all_areas else 0,
            "std_area_pct": round(float(np.std(all_areas)) * 100, 3) if all_areas else 0,
        },
        "class_distribution_pct": {
            cls: round(agg[cls] / agg["total"] * 100, 1) if agg["total"] > 0 else 0
            for cls in CLASS_NAMES
        },
    }


def estimate_particle_size_um(
    bbox_area_pct: float,
    image_width_px: int,
    image_height_px: int,
    scale_um_per_px: float = 1.0,
) -> float:
    """
    Estimate particle size in micrometers using microscope scale.
    
    Args:
        bbox_area_pct: bbox area as fraction of image (0-1)
        image_width_px: image width in pixels
        image_height_px: image height in pixels
        scale_um_per_px: microscope scale factor (µm per pixel)
                        Default=1.0 (not calibrated)
    
    Returns:
        Estimated particle area in µm²
    """
    area_px2 = bbox_area_pct * image_width_px * image_height_px
    area_um2 = area_px2 * (scale_um_per_px ** 2)
    return round(area_um2, 2)
