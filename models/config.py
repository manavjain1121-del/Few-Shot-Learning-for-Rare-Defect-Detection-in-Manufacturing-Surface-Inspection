"""Centralized configuration for Few-Shot Rare Defect Inspection."""

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class FSLConfig:
    # Dataset & Image geometry
    image_size: Tuple[int, int] = (256, 256)
    defect_classes: List[str] = field(
        default_factory=lambda: [
            "nominal",
            "hairline_crack",
            "micro_pitting",
            "solder_bridge",
            "weave_delamination",
            "oil_inclusion",
        ]
    )

    # Backbone & Multi-scale feature alignment
    backbone_name: str = "wide_resnet50_2"
    pretrained: bool = True
    freeze_backbone_stages: int = 2  # Freeze stem + layer1/layer2; adapt layer3 + projection
    proj_dim: int = 256
    patch_grid_size: int = 16  # 16x16 = 256 spatial patch embeddings per image

    # Episodic Meta-Learning setup
    n_way: int = 5
    k_shot: int = 5
    q_query: int = 5
    episodes_per_epoch: int = 120
    epochs: int = 60

    # Metric head & Loss
    distance_metric: str = "cosine"  # "cosine" | "euclidean" | "mahalanobis"
    temperature: float = 16.0
    focal_gamma: float = 2.0
    anomaly_threshold: float = 0.52

    # Optimization
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    seed: int = 42
    checkpoint_dir: str = "./checkpoints"
