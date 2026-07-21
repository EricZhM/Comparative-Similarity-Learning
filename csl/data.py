from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Subset
from torchvision import datasets, transforms

DATASETS = ("mnist", "fashionmnist", "kmnist")
STATS = {
    "mnist": ((0.1307,), (0.3081,)),
    "fashionmnist": ((0.2860,), (0.3530,)),
    "kmnist": ((0.1904,), (0.3475,)),
}


def load_dataset(name: str, root: Path, train: bool, download: bool, max_items: int | None = None):
    if name not in DATASETS:
        raise ValueError(f"Unsupported dataset '{name}'. Minimal CSL supports: {', '.join(DATASETS)}")
    cls = {"mnist": datasets.MNIST, "fashionmnist": datasets.FashionMNIST, "kmnist": datasets.KMNIST}[name]
    mean, std = STATS[name]
    dataset = cls(root=str(root), train=train, download=download, transform=transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ]))
    if max_items is not None:
        dataset = Subset(dataset, list(range(min(max_items, len(dataset)))))
    return dataset


def get_labels(dataset, name: str) -> torch.Tensor:
    if isinstance(dataset, Subset):
        labels = get_labels(dataset.dataset, name)
        return labels[torch.as_tensor(dataset.indices, dtype=torch.long)]
    if not hasattr(dataset, "targets"):
        raise AttributeError("Expected torchvision dataset with .targets")
    return torch.as_tensor(dataset.targets, dtype=torch.long)


def class_prior(labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    counts = torch.bincount(labels, minlength=num_classes).float()
    return counts / counts.sum()


def build_class_index(labels: torch.Tensor, num_classes: int) -> list[np.ndarray]:
    labels_np = labels.numpy()
    index = [np.where(labels_np == c)[0].astype(np.int64) for c in range(num_classes)]
    empty = [c for c, values in enumerate(index) if len(values) < 2]
    if empty:
        raise ValueError(f"Each class needs at least two samples for comparative sampling; empty/small classes: {empty}")
    return index


def sample_from_branch(anchor_idx: int, anchor_class: int, same_prob: float, class_index: Sequence[np.ndarray]) -> int:
    if np.random.rand() < same_prob:
        candidates = class_index[anchor_class]
        candidates = candidates[candidates != anchor_idx]
        return int(np.random.choice(candidates))
    other_class = np.random.randint(0, len(class_index) - 1)
    if other_class >= anchor_class:
        other_class += 1
    return int(np.random.choice(class_index[other_class]))


def sample_comparative_triplets(
    labels: torch.Tensor,
    class_index: Sequence[np.ndarray],
    batch_size: int,
    rho_high: float,
    rho_low: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = int(labels.numel())
    labels_np = labels.numpy()
    anchor = np.random.randint(0, n, size=batch_size, dtype=np.int64)
    high = np.empty(batch_size, dtype=np.int64)
    low = np.empty(batch_size, dtype=np.int64)
    for i, anchor_idx in enumerate(anchor):
        anchor_class = int(labels_np[int(anchor_idx)])
        high[i] = sample_from_branch(int(anchor_idx), anchor_class, rho_high, class_index)
        low[i] = sample_from_branch(int(anchor_idx), anchor_class, rho_low, class_index)
    return anchor, high, low


def fetch_images(dataset, indices: np.ndarray, device: torch.device) -> torch.Tensor:
    images = [dataset[int(i)][0] for i in indices]
    return torch.stack(images, dim=0).to(device)
