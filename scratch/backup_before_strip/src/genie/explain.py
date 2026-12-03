"""
GENIE-Forensics — Step 4: Explainability & Spatial Localization Layer
Generates Grad-CAM localization heatmaps, bounding coordinates, and IoU faithfulness metrics.
"""

from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def gradcam(model: torch.nn.Module, unit: torch.Tensor, output_path: Path) -> Dict[str, Any]:
    """
    Computes spatial-branch Grad-CAM influence on the stego classification logit.
    Extracts spatial localization heatmap and bounding box coordinates [x_min, y_min, x_max, y_max].
    """
    model.eval()
    model.zero_grad(set_to_none=True)
    
    result = model(unit[None])
    feature = result["spatial_features"]
    
    # Calculate gradient of stego logit w.r.t spatial features
    gradient = torch.autograd.grad(result["logit"].sum(), feature, retain_graph=False)[0]
    weights = gradient.mean(dim=(-2, -1), keepdim=True)
    heat = torch.relu((weights * feature).sum(1, keepdim=True))
    
    # Interpolate to input image dimensions
    heat = F.interpolate(heat, size=unit.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    maximum = float(heat.max().detach())
    
    if maximum > 0:
        heat = heat / maximum
    
    heat_np = heat.detach().cpu().numpy()
    
    # Save 8-bit visual heatmap
    array = (heat_np * 255).astype(np.uint8)
    Image.fromarray(array).save(output_path)
    
    # Compute spatial localization bounding box for significant activation (intensity > 0.4)
    active_mask = heat_np > 0.4
    if np.any(active_mask):
        rows = np.any(active_mask, axis=1)
        cols = np.any(active_mask, axis=0)
        row_idx = np.where(rows)[0]
        col_idx = np.where(cols)[0]
        y_min, y_max = int(row_idx[0]), int(row_idx[-1])
        x_min, x_max = int(col_idx[0]), int(col_idx[-1])
        y_indices, x_indices = np.where(active_mask)
        center_of_mass = [float(np.mean(x_indices)), float(np.mean(y_indices))]
        area_ratio = float(np.sum(active_mask) / (heat_np.shape[0] * heat_np.shape[1]))
    else:
        h, w = heat_np.shape
        x_min, y_min, x_max, y_max = 0, 0, w, h
        center_of_mass = [w / 2.0, h / 2.0]
        area_ratio = 1.0

    return {
        "method": "spatial_branch_GradCAM",
        "target": "stego_logit",
        "flat_map": maximum == 0,
        "interpretation": "model_influence_not_payload_location",
        "spatial_localization": {
            "bounding_box": {
                "x_min": x_min,
                "y_min": y_min,
                "x_max": x_max,
                "y_max": y_max
            },
            "center_of_mass": [round(c, 2) for c in center_of_mass],
            "area_ratio": round(area_ratio, 4),
            "peak_intensity": round(maximum, 4)
        }
    }


def compute_localization_iou(
    heatmap_array: np.ndarray,
    ground_truth_mask: np.ndarray,
    threshold: float = 0.5
) -> float:
    """
    Quantitative Faithfulness Metric (Section 14 / Step 6):
    Computes Intersection-over-Union (IoU) between the predicted Grad-CAM localization
    and the actual known stego perturbation mask.
    """
    pred_bin = heatmap_array >= threshold
    gt_bin = ground_truth_mask >= threshold
    
    intersection = np.logical_and(pred_bin, gt_bin).sum()
    union = np.logical_or(pred_bin, gt_bin).sum()
    
    if union == 0:
        return 1.0 if not np.any(gt_bin) else 0.0
    return float(intersection / union)
