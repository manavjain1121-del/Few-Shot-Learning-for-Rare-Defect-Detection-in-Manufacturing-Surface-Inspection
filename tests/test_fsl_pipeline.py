"""Pytest unit tests verifying episodic sampling, prototype shapes, and metric invariants."""

import numpy as np
import torch
import torch.nn as nn

from data.episodic_sampler import EpisodicBatchSampler
from models.gradcam_localizer import extract_defect_bboxes
from models.prototypical_net import SpatialPrototypicalNet


class _StubBackbone(nn.Module):
    def __init__(self, proj_dim: int = 32):
        super().__init__()
        self.conv = nn.Conv2d(3, proj_dim, kernel_size=1)

    def forward(self, x: torch.Tensor):
        f = self.conv(x[:, :, ::8, ::8])
        return torch.nn.functional.normalize(f, p=2, dim=1), f


def test_episodic_sampler_produces_exact_n_way_k_shot_q_query():
    class_indices = {c: list(range(c * 20, (c + 1) * 20)) for c in range(6)}
    sampler = EpisodicBatchSampler(class_indices, n_way=5, k_shot=3, q_query=4, num_episodes=10)
    batches = list(sampler)
    assert len(batches) == 10
    for batch in batches:
        assert len(batch) == 5 * (3 + 4)
        assert len(set(batch)) == len(batch)


def test_protonet_forward_episode_shapes_and_cosine_bounds():
    backbone = _StubBackbone(proj_dim=32)
    net = SpatialPrototypicalNet(backbone, distance_metric="cosine", temperature=10.0)
    sup = torch.randn(5 * 3, 3, 64, 64)
    qry = torch.randn(5 * 2, 3, 64, 64)

    out = net.forward_episode(sup, qry, n_way=5, k_shot=3)
    assert out["logits"].shape == (10, 5)
    assert out["prototypes"].shape == (5, 32)
    assert out["anomaly_map"].shape == (10, 64, 64)
    assert torch.all(out["anomaly_map"] >= 0.0) and torch.all(out["anomaly_map"] <= 1.0)


def test_extract_defect_bboxes_isolates_synthetic_anomaly():
    amap = np.zeros((128, 128), dtype=np.float32)
    amap[40:72, 50:90] = 0.88
    boxes = extract_defect_bboxes(amap, threshold=0.5, min_area_px=25)
    assert len(boxes) == 1
    x, y, w, h, peak = boxes[0]
    assert 48 <= x <= 52 and 38 <= y <= 42
    assert peak > 0.85
