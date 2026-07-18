from __future__ import annotations

from typing import Any

import numpy as np


def native_random_crop_pair(
    image: np.ndarray,
    mask: np.ndarray,
    crop_size: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    rgb = np.asarray(image)
    target = np.asarray(mask)
    if crop_size < 1:
        raise ValueError("crop_size must be positive")
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("image must be HxWx3")
    if target.ndim != 2 or target.shape != rgb.shape[:2]:
        raise ValueError("mask must match the image spatial shape")

    height, width = target.shape
    pad_bottom = max(0, crop_size - height)
    pad_right = max(0, crop_size - width)
    if pad_bottom or pad_right:
        rgb = np.pad(
            rgb,
            ((0, pad_bottom), (0, pad_right), (0, 0)),
            mode="edge",
        )
        target = np.pad(
            target,
            ((0, pad_bottom), (0, pad_right)),
            mode="constant",
            constant_values=0,
        )
        height, width = target.shape

    top = int(rng.integers(0, height - crop_size + 1))
    left = int(rng.integers(0, width - crop_size + 1))
    return (
        np.ascontiguousarray(rgb[top : top + crop_size, left : left + crop_size]),
        np.ascontiguousarray(target[top : top + crop_size, left : left + crop_size]),
        (top, left),
    )


def native_mixed_crop_pair(
    image: np.ndarray,
    mask: np.ndarray,
    crop_size: int,
    rng: np.random.Generator,
    *,
    rare_class_ids: set[int],
    rare_crop_probability: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if not 0.0 <= rare_crop_probability <= 1.0:
        raise ValueError("rare_crop_probability must satisfy 0 <= probability <= 1")
    rgb = np.asarray(image)
    target = np.asarray(mask)
    if crop_size < 1:
        raise ValueError("crop_size must be positive")
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("image must be HxWx3")
    if target.ndim != 2 or target.shape != rgb.shape[:2]:
        raise ValueError("mask must match the image spatial shape")

    height, width = target.shape
    pad_bottom = max(0, crop_size - height)
    pad_right = max(0, crop_size - width)
    if pad_bottom or pad_right:
        rgb = np.pad(rgb, ((0, pad_bottom), (0, pad_right), (0, 0)), mode="edge")
        target = np.pad(
            target,
            ((0, pad_bottom), (0, pad_right)),
            mode="constant",
            constant_values=0,
        )
        height, width = target.shape

    targeted = bool(rng.random() < rare_crop_probability)
    present_classes = [
        class_id
        for class_id in sorted(int(value) for value in rare_class_ids)
        if bool(np.any(target == class_id))
    ]
    fallback = targeted and not present_classes
    target_class_id: int | None = None
    if targeted and present_classes:
        target_class_id = int(present_classes[int(rng.integers(len(present_classes)))])
        pixels = np.argwhere(target == target_class_id)
        target_y, target_x = (
            int(value) for value in pixels[int(rng.integers(len(pixels)))]
        )
        top_min = max(0, target_y - crop_size + 1)
        top_max = min(target_y, height - crop_size)
        left_min = max(0, target_x - crop_size + 1)
        left_max = min(target_x, width - crop_size)
        top = int(rng.integers(top_min, top_max + 1))
        left = int(rng.integers(left_min, left_max + 1))
    else:
        top = int(rng.integers(0, height - crop_size + 1))
        left = int(rng.integers(0, width - crop_size + 1))

    cropped_image = np.ascontiguousarray(
        rgb[top : top + crop_size, left : left + crop_size]
    )
    cropped_mask = np.ascontiguousarray(
        target[top : top + crop_size, left : left + crop_size]
    )
    rare_pixels_by_class = {
        str(class_id): int((cropped_mask == class_id).sum())
        for class_id in sorted(int(value) for value in rare_class_ids)
    }
    rare_presence_by_class = {
        class_id: int(count > 0) for class_id, count in rare_pixels_by_class.items()
    }
    target_hit = bool(
        target_class_id is not None and rare_pixels_by_class[str(target_class_id)] > 0
    )
    metadata: dict[str, Any] = {
        "crop_top": top,
        "crop_left": left,
        "policy_draw": "targeted" if targeted else "uniform",
        "fallback": fallback,
        "target_class_id": target_class_id,
        "target_hit": target_hit,
        "rare_presence_by_class": rare_presence_by_class,
        "rare_pixels_by_class": rare_pixels_by_class,
    }
    return cropped_image, cropped_mask, metadata


def sliding_window_positions(length: int, tile_size: int, overlap: int) -> list[int]:
    if length < 1:
        raise ValueError("length must be positive")
    if tile_size < 1:
        raise ValueError("tile_size must be positive")
    if overlap < 0 or overlap >= tile_size:
        raise ValueError("overlap must satisfy 0 <= overlap < tile_size")
    if length <= tile_size:
        return [0]
    stride = tile_size - overlap
    positions = list(range(0, length - tile_size + 1, stride))
    terminal = length - tile_size
    if positions[-1] != terminal:
        positions.append(terminal)
    return positions


def tiled_model_logits(
    model: Any,
    image: Any,
    *,
    tile_size: int,
    overlap: int,
) -> Any:
    import torch
    import torch.nn.functional as F

    if image.ndim != 4 or image.shape[0] != 1:
        raise ValueError("tiled_model_logits requires a 1xCxHxW tensor")
    if overlap < 0 or overlap >= tile_size:
        raise ValueError("overlap must satisfy 0 <= overlap < tile_size")
    original_height, original_width = int(image.shape[-2]), int(image.shape[-1])
    pad_bottom = max(0, tile_size - original_height)
    pad_right = max(0, tile_size - original_width)
    padded = F.pad(image, (0, pad_right, 0, pad_bottom), mode="replicate")
    height, width = int(padded.shape[-2]), int(padded.shape[-1])
    y_positions = sliding_window_positions(height, tile_size, overlap)
    x_positions = sliding_window_positions(width, tile_size, overlap)

    summed = None
    counts = None
    for top in y_positions:
        for left in x_positions:
            tile = padded[..., top : top + tile_size, left : left + tile_size]
            tile_logits = model(tile)
            if tile_logits.ndim != 4 or tile_logits.shape[0] != 1:
                raise ValueError("model must return a 1xCxHxW tensor")
            if tuple(tile_logits.shape[-2:]) != (tile_size, tile_size):
                raise ValueError("model output must preserve tile spatial shape")
            if summed is None:
                summed = torch.zeros(
                    (1, int(tile_logits.shape[1]), height, width),
                    dtype=tile_logits.dtype,
                    device=tile_logits.device,
                )
                counts = torch.zeros(
                    (1, 1, height, width),
                    dtype=tile_logits.dtype,
                    device=tile_logits.device,
                )
            summed[..., top : top + tile_size, left : left + tile_size] += tile_logits
            counts[..., top : top + tile_size, left : left + tile_size] += 1
    if summed is None or counts is None:
        raise RuntimeError("no inference tiles were generated")
    averaged = summed / counts.clamp_min(1)
    return averaged[..., :original_height, :original_width]
