"""Spatial Patch Prototypical Network for Few-Shot Rare Defect Detection."""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialPrototypicalNet(nn.Module):
    """Computes mask-guided or Top-p salient patch prototypes and classifies query patches.

    Supports Cosine Similarity, Squared Euclidean, and Diagonal Mahalanobis metrics,
    returning both image-level class logits and spatial pixel-level anomaly maps.
    """

    def __init__(
        self,
        backbone: nn.Module,
        distance_metric: str = "cosine",
        temperature: float = 16.0,
        top_p_salient: float = 0.25,
    ):
        super().__init__()
        self.backbone = backbone
        self.distance_metric = distance_metric
        self.temperature = temperature
        self.top_p_salient = top_p_salient

    def pool_support_descriptor(
        self,
        spatial_emb: torch.Tensor,
        masks: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Pools spatial feature map [B, D, Hp, Wp] into image-level descriptors [B, D].

        When rough defect masks are supplied, foreground defect patches are weighted
        higher; otherwise Top-p patch pooling isolates localized rare anomalies from
        abundant background texture.
        """
        b, d, hp, wp = spatial_emb.shape
        if masks is not None and masks.sum(dim=(1, 2, 3)).min() > 0:
            m_down = F.interpolate(masks, size=(hp, wp), mode="bilinear", align_corners=False)
            weights = m_down + 0.05  # Soft background residual for stability
            weighted = (spatial_emb * weights).sum(dim=(2, 3)) / (weights.sum(dim=(2, 3)) + 1e-6)
            return F.normalize(weighted, p=2, dim=1)

        # Unmasked fallback: Top-p spatial saliency pooling based on L2 deviation from image mean
        patches = spatial_emb.flatten(2)  # [B, D, Hp*Wp]
        mean_vec = patches.mean(dim=2, keepdim=True)
        saliency = torch.norm(patches - mean_vec, dim=1)  # [B, Hp*Wp]
        k_top = max(1, int(hp * wp * self.top_p_salient))
        _, top_idx = torch.topk(saliency, k=k_top, dim=1)
        gathered = torch.gather(patches, 2, top_idx.unsqueeze(1).expand(-1, d, -1))
        pooled = gathered.mean(dim=2)
        return F.normalize(pooled, p=2, dim=1)

    def compute_prototypes(
        self,
        support_imgs: torch.Tensor,
        n_way: int,
        k_shot: int,
        support_masks: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Builds class prototypes [N, D] and per-class variance [N, D] from N*K support shots."""
        spatial_emb, _ = self.backbone(support_imgs)
        descriptors = self.pool_support_descriptor(spatial_emb, support_masks)  # [N*K, D]
        grouped = descriptors.view(n_way, k_shot, -1)
        prototypes = F.normalize(grouped.mean(dim=1), p=2, dim=1)
        variances = grouped.var(dim=1, unbiased=False) + 1e-4
        return prototypes, variances

    def score_embeddings(
        self,
        query_vecs: torch.Tensor,
        prototypes: torch.Tensor,
        variances: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Computes similarity logits [M, N] between M query vectors and N prototypes."""
        if self.distance_metric == "cosine":
            q_norm = F.normalize(query_vecs, p=2, dim=1)
            p_norm = F.normalize(prototypes, p=2, dim=1)
            return self.temperature * torch.matmul(q_norm, p_norm.t())

        if self.distance_metric == "euclidean":
            dists = torch.cdist(query_vecs, prototypes, p=2) ** 2
            return -dists

        if self.distance_metric == "mahalanobis":
            if variances is None:
                variances = torch.ones_like(prototypes)
            diff = query_vecs.unsqueeze(1) - prototypes.unsqueeze(0)  # [M, N, D]
            inv_var = 1.0 / (variances.unsqueeze(0) + 1e-4)
            maha_sq = (diff.pow(2) * inv_var).sum(dim=2)
            return -0.1 * maha_sq

        raise ValueError(f"Unsupported metric: {self.distance_metric}")

    def forward_episode(
        self,
        support_imgs: torch.Tensor,
        query_imgs: torch.Tensor,
        n_way: int,
        k_shot: int,
        support_masks: Optional[torch.Tensor] = None,
        nominal_idx: int = 0,
    ) -> Dict[str, torch.Tensor]:
        prototypes, variances = self.compute_prototypes(support_imgs, n_way, k_shot, support_masks)

        q_spatial, _ = self.backbone(query_imgs)  # [Q_total, D, Hp, Wp]
        q_desc = self.pool_support_descriptor(q_spatial, None)
        logits = self.score_embeddings(q_desc, prototypes, variances)

        # Dense pixel-grid anomaly localization map: distance from nominal prototype
        b, d, hp, wp = q_spatial.shape
        flat_patches = q_spatial.permute(0, 2, 3, 1).reshape(-1, d)  # [B*Hp*Wp, D]
        patch_logits = self.score_embeddings(flat_patches, prototypes, variances)
        patch_probs = F.softmax(patch_logits, dim=1).view(b, hp, wp, n_way)

        # Anomaly score = 1 - P(nominal) at each spatial patch
        anomaly_lowres = 1.0 - patch_probs[..., nominal_idx]
        anomaly_map = F.interpolate(
            anomaly_lowres.unsqueeze(1),
            size=query_imgs.shape[-2:],
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)

        return {
            "logits": logits,
            "prototypes": prototypes,
            "anomaly_map": anomaly_map,
            "patch_probs": patch_probs,
        }
