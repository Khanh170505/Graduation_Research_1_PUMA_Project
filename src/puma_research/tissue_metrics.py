from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .protocol_registry import AggregationMethod


def micro_tissue_with_support(
    gt_masks: list[str | Path],
    pred_masks: list[str | Path],
    class_map: dict[int, str],
    eps: float = 1e-5,
) -> dict[str, object]:
    if len(gt_masks) != len(pred_masks) or not gt_masks:
        raise ValueError("gt_masks and pred_masks must be non-empty and have equal length")

    per_class: dict[str, dict[str, object]] = {}
    for class_id, class_name in class_map.items():
        intersection = 0
        gt_pixels = 0
        pred_pixels = 0
        for gt_path, pred_path in zip(gt_masks, pred_masks):
            gt = np.asarray(Image.open(gt_path), dtype=np.uint8)
            pred_image = Image.open(pred_path).resize(
                (gt.shape[1], gt.shape[0]), Image.Resampling.NEAREST
            )
            pred = np.asarray(pred_image, dtype=np.uint8)
            gt_class = gt == class_id
            pred_class = pred == class_id
            intersection += int(np.logical_and(gt_class, pred_class).sum())
            gt_pixels += int(gt_class.sum())
            pred_pixels += int(pred_class.sum())

        denominator = gt_pixels + pred_pixels
        dice = (
            0.0
            if intersection == 0
            else float((2 * intersection) / denominator)
        )
        per_class[class_name] = {
            "dice": dice,
            "intersection": intersection,
            "gt_pixels": gt_pixels,
            "pred_pixels": pred_pixels,
            "present_in_ground_truth": gt_pixels > 0,
        }

    return {
        "aggregation_method": AggregationMethod.TISSUE_MICRO.value,
        "per_class": per_class,
        "average_micro_dice": float(
            np.mean([item["dice"] for item in per_class.values()])
        ),
    }
