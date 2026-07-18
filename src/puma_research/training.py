from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from collections import Counter
from typing import Iterable

import numpy as np


@dataclass
class BestCheckpointState:
    mode: str
    best_metric: float | None = None
    best_epoch: int | None = None

    def __post_init__(self) -> None:
        if self.mode not in {"min", "max"}:
            raise ValueError("mode must be 'min' or 'max'")

    def update(self, epoch: int, metric: float) -> bool:
        metric = float(metric)
        if self.best_metric is None:
            self.best_metric = metric
            self.best_epoch = int(epoch)
            return True
        improved = metric < self.best_metric if self.mode == "min" else metric > self.best_metric
        if improved:
            self.best_metric = metric
            self.best_epoch = int(epoch)
            return True
        return False


def dice_per_class_from_labels(pred: np.ndarray, target: np.ndarray, num_classes: int, eps: float = 1e-7) -> dict[int, float]:
    pred = np.asarray(pred)
    target = np.asarray(target)
    scores: dict[int, float] = {}
    for class_id in range(num_classes):
        pred_mask = pred == class_id
        target_mask = target == class_id
        denom = pred_mask.sum() + target_mask.sum()
        if denom == 0:
            scores[class_id] = 1.0
            continue
        inter = np.logical_and(pred_mask, target_mask).sum()
        scores[class_id] = float((2.0 * inter + eps) / (denom + eps))
    return scores


def mean_foreground_dice(scores: dict[int, float]) -> float:
    values = [value for class_id, value in scores.items() if class_id != 0]
    return float(np.mean(values)) if values else 0.0


def class_balanced_weights(labels: Iterable[str], classes: list[str], power: float = 0.5) -> np.ndarray:
    counts = Counter(labels)
    raw = np.asarray([1.0 / max(float(counts.get(label, 0)), 1.0) ** power for label in classes], dtype=np.float32)
    return raw / max(float(raw.mean()), 1e-12)


def sample_weights_from_labels(labels: Iterable[str], classes: list[str]) -> list[float]:
    allowed = set(classes)
    counts = Counter(label for label in labels if label in allowed)
    return [1.0 / max(float(counts.get(label, 0)), 1.0) for label in labels]


def pixel_class_weights_from_counts(
    counts: Iterable[int | float],
    power: float = 0.5,
    max_weight: float = 6.0,
    background_weight: float | None = None,
) -> np.ndarray:
    counts_arr = np.asarray(list(counts), dtype=np.float64)
    safe_counts = np.maximum(counts_arr, 1.0)
    raw = 1.0 / np.power(safe_counts, power)
    raw = raw / max(float(raw.mean()), 1e-12)
    if max_weight > 0:
        raw = np.minimum(raw, float(max_weight))
    if background_weight is not None and len(raw) > 0:
        raw[0] = float(background_weight)
    return raw.astype(np.float32)


def sample_weights_from_class_presence(
    class_presence: Iterable[set[int]],
    rare_class_ids: set[int],
    rare_boost: float = 2.0,
) -> list[float]:
    weights = []
    for present in class_presence:
        rare_hits = len(set(present) & rare_class_ids)
        weights.append(1.0 + float(rare_boost) * rare_hits)
    return weights


def focal_cross_entropy(logits, target, weight=None, gamma: float = 2.0):
    import torch
    import torch.nn.functional as F

    ce = F.cross_entropy(logits, target, reduction="none")
    pt = torch.exp(-ce)
    loss = ((1.0 - pt) ** gamma) * ce
    if weight is not None:
        sample_weight = weight.to(logits.device)[target]
        loss = loss * sample_weight
        return loss.sum() / sample_weight.sum().clamp_min(1e-12)
    return loss.mean()


def make_center_heatmap(
    centers: Iterable[tuple[float, float]],
    height: int,
    width: int,
    sigma: float = 2.0,
) -> np.ndarray:
    heatmap = np.zeros((height, width), dtype=np.float32)
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    radius = max(1, int(round(3 * sigma)))
    for x, y in centers:
        cx = int(round(x))
        cy = int(round(y))
        x0 = max(0, cx - radius)
        x1 = min(width - 1, cx + radius)
        y0 = max(0, cy - radius)
        y1 = min(height - 1, cy + radius)
        if x0 > x1 or y0 > y1:
            continue
        yy, xx = np.mgrid[y0 : y1 + 1, x0 : x1 + 1]
        patch = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma * sigma))
        heatmap[y0 : y1 + 1, x0 : x1 + 1] = np.maximum(heatmap[y0 : y1 + 1, x0 : x1 + 1], patch)
    return heatmap


def extract_local_maxima(heatmap: np.ndarray, threshold: float = 0.35, min_distance: int = 8) -> list[tuple[float, float, float]]:
    heatmap = np.asarray(heatmap, dtype=np.float32)
    candidates = np.argwhere(heatmap >= threshold)
    if len(candidates) == 0:
        return []
    order = sorted(candidates, key=lambda yx: float(heatmap[yx[0], yx[1]]), reverse=True)
    selected: list[tuple[float, float, float]] = []
    min_dist_sq = float(min_distance * min_distance)
    cell_size = max(int(min_distance), 1)
    spatial_grid: dict[tuple[int, int], list[tuple[float, float, float]]] = {}
    for y, x in order:
        score = float(heatmap[y, x])
        cell_x, cell_y = int(x) // cell_size, int(y) // cell_size
        neighbours = (
            peak
            for offset_y in (-1, 0, 1)
            for offset_x in (-1, 0, 1)
            for peak in spatial_grid.get((cell_x + offset_x, cell_y + offset_y), [])
        )
        if all(
            (x - sx) ** 2 + (y - sy) ** 2 >= min_dist_sq
            for sx, sy, _ in neighbours
        ):
            peak = (float(x), float(y), score)
            selected.append(peak)
            spatial_grid.setdefault((cell_x, cell_y), []).append(peak)
    return selected


def save_checkpoint(path: str | Path, payload: dict) -> None:
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
