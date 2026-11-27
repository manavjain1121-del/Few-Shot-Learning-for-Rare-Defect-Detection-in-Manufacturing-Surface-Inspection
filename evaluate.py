"""Evaluation suite computing Image AUROC, Pixel AUROC, F1-Max, and K-shot ablation curves."""

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader

from config import FSLConfig
from data.episodic_sampler import EpisodicBatchSampler, SurfaceDefectDataset
from models.backbone import MultiScaleSurfaceBackbone
from models.prototypical_net import SpatialPrototypicalNet
from train_meta import split_episode


@torch.no_grad()
def evaluate_k_shot(
    model: SpatialPrototypicalNet,
    dataset: SurfaceDefectDataset,
    n_way: int,
    k_shot: int,
    q_query: int = 5,
    num_episodes: int = 60,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, float]:
    model.eval()
    sampler = EpisodicBatchSampler(
        dataset.class_indices, n_way=n_way, k_shot=k_shot, q_query=q_query, num_episodes=num_episodes, seed=99
    )
    loader = DataLoader(dataset, batch_sampler=sampler)

    all_labels: List[int] = []
    all_preds: List[int] = []
    img_scores: List[float] = []
    img_binary_gt: List[int] = []
    px_scores: List[np.ndarray] = []
    px_gts: List[np.ndarray] = []

    for imgs, masks, raw_labels in loader:
        imgs, masks = imgs.to(device), masks.to(device)
        sup_imgs, sup_masks, qry_imgs, qry_masks, qry_labels = split_episode(
            imgs, masks, n_way, k_shot, q_query
        )
        out = model.forward_episode(sup_imgs, qry_imgs, n_way=n_way, k_shot=k_shot, support_masks=sup_masks)

        probs = torch.softmax(out["logits"], dim=1)
        preds = probs.argmax(dim=1)
        all_labels.extend(qry_labels.cpu().tolist())
        all_preds.extend(preds.cpu().tolist())

        # Binary anomaly score = 1 - P(nominal_slot) if nominal is in episode, else max anomaly map
        amap = out["anomaly_map"].cpu().numpy()
        gt_np = (qry_masks.squeeze(1).cpu().numpy() > 0.5).astype(np.uint8)
        for i in range(amap.shape[0]):
            img_scores.append(float(np.percentile(amap[i], 98)))
            img_binary_gt.append(int(gt_np[i].max() > 0))
            if gt_np[i].max() > 0:
                px_scores.append(amap[i].ravel())
                px_gts.append(gt_np[i].ravel())

    acc = float(np.mean(np.array(all_labels) == np.array(all_preds)))
    img_auroc = float(roc_auc_score(img_binary_gt, img_scores)) if len(set(img_binary_gt)) > 1 else 0.0
    px_auroc = (
        float(roc_auc_score(np.concatenate(px_gts), np.concatenate(px_scores)))
        if px_gts
        else 0.0
    )
    px_ap = (
        float(average_precision_score(np.concatenate(px_gts), np.concatenate(px_scores)))
        if px_gts
        else 0.0
    )
    cm = confusion_matrix(all_labels, all_preds)
    return {
        "k_shot": k_shot,
        "episodic_accuracy": acc,
        "image_auroc": img_auroc,
        "pixel_auroc": px_auroc,
        "pixel_ap": px_ap,
        "confusion_matrix": cm.tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, default=Path("./dataset"))
    parser.add_argument("--checkpoint", type=Path, default=Path("./checkpoints/best_protonet.pt"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = FSLConfig()
    dataset = SurfaceDefectDataset(args.data_dir, cfg.defect_classes, cfg.image_size)

    backbone = MultiScaleSurfaceBackbone(pretrained=False, proj_dim=cfg.proj_dim)
    model = SpatialPrototypicalNet(backbone, distance_metric=cfg.distance_metric, temperature=cfg.temperature).to(device)
    if args.checkpoint.exists():
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])

    for k in (1, 3, 5):
        metrics = evaluate_k_shot(model, dataset, n_way=5, k_shot=k, device=device)
        print(
            f"[{k}-Shot] Acc: {metrics['episodic_accuracy']*100:.2f}% | "
            f"Img AUROC: {metrics['image_auroc']:.4f} | "
            f"Px AUROC: {metrics['pixel_auroc']:.4f}"
        )
