from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .labels import TISSUE_ID_TO_NAME


def sample_tissue_id_at_xy(mask: np.ndarray, x: float, y: float, background_id: int = 0) -> int:
    px = int(round(float(x)))
    py = int(round(float(y)))
    if py < 0 or px < 0 or py >= mask.shape[0] or px >= mask.shape[1]:
        return int(background_id)
    return int(mask[py, px])


def sample_tissue_name_at_xy(mask: np.ndarray, x: float, y: float, background_id: int = 0) -> str:
    label_id = sample_tissue_id_at_xy(mask, x, y, background_id=background_id)
    return TISSUE_ID_TO_NAME.get(label_id, str(label_id))


def sample_tissue_posterior_at_xy(
    posterior: np.ndarray,
    x: float,
    y: float,
    background_id: int = 0,
) -> np.ndarray:
    values = np.asarray(posterior, dtype=np.float64)
    if values.ndim != 3 or values.shape[2] < 2:
        raise ValueError("tissue posterior must have shape HxWxC with C >= 2")
    if not 0 <= background_id < values.shape[2]:
        raise ValueError("background_id is outside posterior channels")
    px = int(round(float(x)))
    py = int(round(float(y)))
    if py < 0 or px < 0 or py >= values.shape[0] or px >= values.shape[1]:
        result = np.zeros(values.shape[2], dtype=np.float64)
        result[background_id] = 1.0
        return result
    result = np.clip(values[py, px], 0.0, None)
    total = float(result.sum())
    if not np.isfinite(total) or total <= 0:
        fallback = np.zeros(values.shape[2], dtype=np.float64)
        fallback[background_id] = 1.0
        return fallback
    return result / total


def normalized_entropy(probabilities: np.ndarray) -> float:
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 1 or len(probs) < 2:
        raise ValueError("probabilities must be a vector with at least two classes")
    probs = np.clip(probs, 0.0, None)
    total = float(probs.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError("probabilities must have positive finite mass")
    probs = probs / total
    nonzero = probs[probs > 0]
    return float(-(nonzero * np.log(nonzero)).sum() / np.log(len(probs)))


def load_tissue_mask(path: str | Path, size: tuple[int, int] | None = None) -> np.ndarray:
    image = Image.open(path)
    if size is not None:
        image = image.resize(size, Image.Resampling.NEAREST)
    arr = np.asarray(image, dtype=np.uint8)
    image.close()
    return arr
