"""Episodic N-Way K-Shot Dataset and Batch Sampler for Few-Shot Surface Inspection."""

from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler
from torchvision import transforms


class SurfaceDefectDataset(Dataset):
    """Loads surface inspection images and optional pixel-level defect masks."""

    def __init__(self, root_dir: Path, classes: List[str], image_size: Tuple[int, int] = (256, 256)):
        self.root_dir = Path(root_dir)
        self.classes = classes
        self.class_to_idx: Dict[str, int] = {c: i for i, c in enumerate(classes)}
        self.image_size = image_size
        self.samples: List[Tuple[Path, Path, int]] = []
        self.class_indices: Dict[int, List[int]] = {i: [] for i in range(len(classes))}

        for cls_name in classes:
            cls_idx = self.class_to_idx[cls_name]
            img_dir = self.root_dir / "images" / cls_name
            msk_dir = self.root_dir / "masks" / cls_name
            if not img_dir.exists():
                continue
            for img_path in sorted(img_dir.glob("*.png")):
                msk_path = msk_dir / img_path.name
                sample_idx = len(self.samples)
                self.samples.append((img_path, msk_path, cls_idx))
                self.class_indices[cls_idx].append(sample_idx)

        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        img_path, msk_path, label = self.samples[idx]
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Unable to read inspection image: {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, self.image_size, interpolation=cv2.INTER_AREA)

        if msk_path.exists():
            msk = cv2.imread(str(msk_path), cv2.IMREAD_GRAYSCALE)
            msk = cv2.resize(msk, self.image_size, interpolation=cv2.INTER_NEAREST)
            mask_tensor = torch.from_numpy((msk > 127).astype(np.float32)).unsqueeze(0)
        else:
            mask_tensor = torch.zeros((1, self.image_size[0], self.image_size[1]), dtype=torch.float32)

        img_tensor = self.transform(rgb)
        return img_tensor, mask_tensor, label


class EpisodicBatchSampler(Sampler[List[int]]):
    """Yields N-way (K_support + Q_query) episode index batches per iteration."""

    def __init__(
        self,
        class_indices: Dict[int, List[int]],
        n_way: int,
        k_shot: int,
        q_query: int,
        num_episodes: int,
        seed: int = 42,
    ):
        super().__init__()
        self.valid_classes = [c for c, idxs in class_indices.items() if len(idxs) >= k_shot + q_query]
        if len(self.valid_classes) < n_way:
            raise ValueError(
                f"Need at least {n_way} classes with >= {k_shot + q_query} samples; "
                f"found {len(self.valid_classes)}."
            )
        self.class_indices = class_indices
        self.n_way = n_way
        self.k_shot = k_shot
        self.q_query = q_query
        self.num_episodes = num_episodes
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.num_episodes

    def __iter__(self) -> Iterator[List[int]]:
        for _ in range(self.num_episodes):
            chosen_classes = self.rng.choice(self.valid_classes, size=self.n_way, replace=False)
            episode_indices: List[int] = []
            for cls in chosen_classes:
                pool = self.class_indices[int(cls)]
                picked = self.rng.choice(pool, size=self.k_shot + self.q_query, replace=False)
                episode_indices.extend(int(i) for i in picked)
            yield episode_indices
