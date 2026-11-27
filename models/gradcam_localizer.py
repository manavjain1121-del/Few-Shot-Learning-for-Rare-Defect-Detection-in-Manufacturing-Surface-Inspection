"""Prototype-Similarity Grad-CAM & Morphological Bounding-Box Defect Localizer."""

from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def compute_prototype_gradcam(
    model: torch.nn.Module,
    query_img: torch.Tensor,
    prototypes: torch.Tensor,
    target_class_idx: int,
) -> np.ndarray:
    """Backpropagates cosine similarity w.r.t. target defect prototype to spatial feature map."""
    model.eval()
    query_img = query_img.clone().detach().requires_grad_(True)
    spatial_emb, _ = model.backbone(query_img)  # [1, D, Hp, Wp]
    spatial_emb.retain_grad()

    pooled = model.pool_support_descriptor(spatial_emb, None)
    sim = F.cosine_similarity(pooled, prototypes[target_class_idx : target_class_idx + 1], dim=1)
    model.zero_grad()
    sim.backward()

    grads = spatial_emb.grad  # [1, D, Hp, Wp]
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * spatial_emb).sum(dim=1, keepdim=True))
    cam_up = F.interpolate(cam, size=query_img.shape[-2:], mode="bilinear", align_corners=False)
    cam_np = cam_up.squeeze().detach().cpu().numpy()
    cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8)
    return cam_np


def extract_defect_bboxes(
    anomaly_map: np.ndarray,
    threshold: float = 0.52,
    min_area_px: int = 36,
) -> List[Tuple[int, int, int, int, float]]:
    """Thresholds a [H, W] anomaly map in [0, 1] and extracts (x, y, w, h, peak_score) boxes."""
    binary = (anomaly_map >= threshold).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    boxes: List[Tuple[int, int, int, int, float]] = []
    for lbl in range(1, num_labels):
        x, y, w, h, area = stats[lbl]
        if area < min_area_px:
            continue
        region_mask = labels == lbl
        peak = float(anomaly_map[region_mask].max())
        boxes.append((int(x), int(y), int(w), int(h), peak))

    boxes.sort(key=lambda b: b[4], reverse=True)
    return boxes
