from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from .geojson_io import PolygonObject
from .metrics import match_nuclei_class_agnostic


def _point_object(label: str, score: float, x: float, y: float) -> PolygonObject:
    return PolygonObject(
        label=label,
        score=score,
        points=[
            (x - 1.0, y - 1.0),
            (x + 1.0, y - 1.0),
            (x + 1.0, y + 1.0),
            (x - 1.0, y + 1.0),
        ],
    )


def annotate_instance_targets(
    frame: pd.DataFrame,
    gt_by_sample: Mapping[str, list[PolygonObject]],
    *,
    distance_threshold: float = 15.0,
) -> pd.DataFrame:
    required = {"sample_id", "x", "y", "pred_class", "score"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"instance frame is missing columns: {missing}")
    if distance_threshold <= 0:
        raise ValueError("distance_threshold must be positive")
    result = frame.copy()
    result["matched_gt"] = False
    result["matched_gt_class"] = ""
    result["matched_distance"] = np.nan

    for sample_id, group in result.groupby("sample_id", sort=False):
        gt_objects = gt_by_sample.get(str(sample_id), [])
        pred_objects = [
            _point_object(
                str(row.pred_class),
                float(row.score),
                float(row.x),
                float(row.y),
            )
            for row in group.itertuples(index=False)
        ]
        matches, _, _ = match_nuclei_class_agnostic(
            gt_objects, pred_objects, distance_threshold
        )
        group_indices = list(group.index)
        for gt_idx, pred_idx, distance in matches:
            row_index = group_indices[pred_idx]
            result.at[row_index, "matched_gt"] = True
            result.at[row_index, "matched_gt_class"] = gt_objects[gt_idx].label
            result.at[row_index, "matched_distance"] = float(distance)

    result["base_correct"] = result["matched_gt"] & (
        result["pred_class"] == result["matched_gt_class"]
    )
    result["is_false_positive"] = ~result["matched_gt"]
    return result
