from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geojson_io import PolygonObject
from .metrics import nuclei_f1, nuclei_scores_from_counts
from .protocol_registry import (
    NUCLEI_CENTROID_MATCHING_RADIUS_PIXELS,
    AggregationMethod,
)


@dataclass(frozen=True)
class NucleiRoiResult:
    sample_id: str
    counts: dict[str, dict[str, int]]
    scores: dict[str, dict[str, float]]
    active_classes: tuple[str, ...]


def evaluate_nuclei_roi(
    sample_id: str,
    gt_objects: list[PolygonObject],
    pred_objects: list[PolygonObject],
    classes: list[str],
    distance_threshold: float = NUCLEI_CENTROID_MATCHING_RADIUS_PIXELS,
) -> NucleiRoiResult:
    scores = nuclei_f1(
        gt_objects,
        pred_objects,
        classes=classes,
        distance_threshold=distance_threshold,
    )
    counts = {
        label: {
            "TP": int(scores[label]["TP"]),
            "FP": int(scores[label]["FP"]),
            "FN": int(scores[label]["FN"]),
        }
        for label in classes
    }
    configured = set(classes)
    active_classes = tuple(
        label
        for label in classes
        if label in configured
        and (
            any(obj.label == label for obj in gt_objects)
            or any(obj.label == label for obj in pred_objects)
        )
    )
    return NucleiRoiResult(
        sample_id=sample_id,
        counts=counts,
        scores=scores,
        active_classes=active_classes,
    )


def aggregate_official_per_roi(
    results: list[NucleiRoiResult],
    classes: list[str],
) -> dict[str, object]:
    if not results:
        raise ValueError("at least one ROI result is required")
    globally_active = [
        label
        for label in classes
        if any(label in result.active_classes for result in results)
    ]
    if not globally_active:
        raise ValueError("official aggregation requires at least one observed nuclei class")
    f1_per_class = {
        label: float(np.mean([result.scores[label]["f1"] for result in results]))
        for label in globally_active
    }
    precision_per_class = {
        label: float(
            np.mean([result.scores[label]["precision"] for result in results])
        )
        for label in globally_active
    }
    recall_per_class = {
        label: float(np.mean([result.scores[label]["recall"] for result in results]))
        for label in globally_active
    }
    return {
        "aggregation_method": AggregationMethod.OFFICIAL_PER_ROI.value,
        "samples": len(results),
        "f1_per_class": f1_per_class,
        "precision_per_class": precision_per_class,
        "recall_per_class": recall_per_class,
        "macro_f1": float(np.mean(list(f1_per_class.values()))),
        "mean_roi_micro_f1": float(
            np.mean([result.scores["micro"]["f1"] for result in results])
        ),
    }


def aggregate_nuclei_counts(
    results: list[NucleiRoiResult],
    classes: list[str],
) -> dict[str, dict[str, float]]:
    counts = {label: {"TP": 0, "FP": 0, "FN": 0} for label in classes}
    for result in results:
        for label in classes:
            for key in ("TP", "FP", "FN"):
                counts[label][key] += int(result.counts[label][key])
    return nuclei_scores_from_counts(counts, classes)
