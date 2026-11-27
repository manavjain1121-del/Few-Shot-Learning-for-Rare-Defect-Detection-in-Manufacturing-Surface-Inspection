"""Episodic Meta-Training Script with Focal Loss for Rare Manufacturing Defect Detection."""

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import FSLConfig
from data.episodic_sampler import EpisodicBatchSampler, SurfaceDefectDataset
from models.backbone import MultiScaleSurfaceBackbone
from models.prototypical_net import SpatialPrototypicalNet


class FocalCrossEntropyLoss(nn.Module):
    """Down-weights easy nominal patches so rare micro-defects dominate gradient updates."""

    def __init__(self, gamma: float = 2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)
        return (((1.0 - pt) ** self.gamma) * ce).mean()


def split_episode(
    imgs: torch.Tensor, masks: torch.Tensor, n_way: int, k_shot: int, q_query: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Splits a flat [N*(K+Q), C, H, W] batch into support and query tensors."""
    per_cls = k_shot + q_query
    imgs_r = imgs.view(n_way, per_cls, *imgs.shape[1:])
    masks_r = masks.view(n_way, per_cls, *masks.shape[1:])

    sup_imgs = imgs_r[:, :k_shot].reshape(n_way * k_shot, *imgs.shape[1:])
    sup_masks = masks_r[:, :k_shot].reshape(n_way * k_shot, *masks.shape[1:])
    qry_imgs = imgs_r[:, k_shot:].reshape(n_way * q_query, *imgs.shape[1:])
    qry_masks = masks_r[:, k_shot:].reshape(n_way * q_query, *masks.shape[1:])

    qry_labels = torch.arange(n_way, device=imgs.device).repeat_interleave(q_query)
    return sup_imgs, sup_masks, qry_imgs, qry_masks, qry_labels


def train(cfg: FSLConfig, data_dir: Path) -> None:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = SurfaceDefectDataset(data_dir, cfg.defect_classes, cfg.image_size)
    sampler = EpisodicBatchSampler(
        dataset.class_indices,
        n_way=cfg.n_way,
        k_shot=cfg.k_shot,
        q_query=cfg.q_query,
        num_episodes=cfg.episodes_per_epoch,
        seed=cfg.seed,
    )
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=2, pin_memory=True)

    backbone = MultiScaleSurfaceBackbone(
        pretrained=cfg.pretrained,
        freeze_stages=cfg.freeze_backbone_stages,
        proj_dim=cfg.proj_dim,
    )
    model = SpatialPrototypicalNet(
        backbone=backbone,
        distance_metric=cfg.distance_metric,
        temperature=cfg.temperature,
    ).to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    criterion = FocalCrossEntropyLoss(gamma=cfg.focal_gamma)

    ckpt_dir = Path(cfg.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_acc = 0.0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss, correct, total = 0.0, 0, 0

        for imgs, masks, _ in tqdm(loader, desc=f"Epoch {epoch}/{cfg.epochs}", leave=False):
            imgs, masks = imgs.to(device), masks.to(device)
            sup_imgs, sup_masks, qry_imgs, qry_masks, qry_labels = split_episode(
                imgs, masks, cfg.n_way, cfg.k_shot, cfg.q_query
            )

            out = model.forward_episode(
                sup_imgs, qry_imgs, n_way=cfg.n_way, k_shot=cfg.k_shot, support_masks=sup_masks
            )
            cls_loss = criterion(out["logits"], qry_labels)

            # Auxiliary spatial localization loss when ground-truth defect masks exist
            has_mask = (qry_masks.sum(dim=(1, 2, 3)) > 0).float()
            loc_loss = F.binary_cross_entropy(
                out["anomaly_map"].clamp(1e-4, 1.0 - 1e-4),
                qry_masks.squeeze(1),
                reduction="none",
            ).mean(dim=(1, 2))
            loss = cls_loss + 0.35 * (loc_loss * has_mask).mean()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=2.0)
            optimizer.step()

            running_loss += loss.item()
            preds = out["logits"].argmax(dim=1)
            correct += int((preds == qry_labels).sum().item())
            total += int(qry_labels.numel())

        scheduler.step()
        epoch_acc = correct / max(1, total)
        epoch_loss = running_loss / max(1, len(loader))
        print(f"[Epoch {epoch:02d}] Loss: {epoch_loss:.4f} | Episodic Acc: {epoch_acc * 100:.2f}%")

        if epoch_acc >= best_acc:
            best_acc = epoch_acc
            torch.save({"model_state": model.state_dict(), "config": cfg}, ckpt_dir / "best_protonet.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, default=Path("./dataset"))
    parser.add_argument("--n_way", type=int, default=5)
    parser.add_argument("--k_shot", type=int, default=5)
    parser.add_argument("--q_query", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()

    config = FSLConfig(n_way=args.n_way, k_shot=args.k_shot, q_query=args.q_query, epochs=args.epochs)
    train(config, args.data_dir)
