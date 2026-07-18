from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.neighbors import KDTree

from .geojson_io import PolygonObject, read_geojson, read_multiple_polygons
from .labels import TISSUE_ID_TO_NAME


def dice_score(gt: np.ndarray, pred: np.ndarray, label_id: int, eps: float = 1e-5) -> float:
    gt_mask = gt == label_id
    pred_mask = pred == label_id
    if not gt_mask.any() and not pred_mask.any():
        return 1.0
    intersection = np.logical_and(gt_mask, pred_mask).sum()
    denom = gt_mask.sum() + pred_mask.sum()
    if intersection == 0:
        return 0.0
    return float((2 * intersection + eps) / (denom + eps))


def tissue_dice(gt_mask_path: str | Path, pred_mask_path: str | Path) -> dict[str, float]:
    gt = np.asarray(Image.open(gt_mask_path), dtype=np.uint8)
    pred = np.asarray(Image.open(pred_mask_path).resize((gt.shape[1], gt.shape[0]), Image.Resampling.NEAREST), dtype=np.uint8)
    scores = {
        TISSUE_ID_TO_NAME[label_id]: dice_score(gt, pred, label_id)
        for label_id in sorted(TISSUE_ID_TO_NAME)
        if label_id != 0
    }
    scores["mean_dice"] = float(np.mean(list(scores.values())))
    return scores


def micro_tissue_dice(gt_masks: list[str | Path], pred_masks: list[str | Path]) -> dict[str, float]:
    per_class = {}
    for label_id, name in TISSUE_ID_TO_NAME.items():
        if label_id == 0:
            continue
        total_inter = 0
        total_denom = 0
        for gt_path, pred_path in zip(gt_masks, pred_masks):
            gt = np.asarray(Image.open(gt_path), dtype=np.uint8)
            pred = np.asarray(Image.open(pred_path).resize((gt.shape[1], gt.shape[0]), Image.Resampling.NEAREST), dtype=np.uint8)
            gt_mask = gt == label_id
            pred_mask = pred == label_id
            total_inter += np.logical_and(gt_mask, pred_mask).sum()
            total_denom += gt_mask.sum() + pred_mask.sum()
        per_class[name] = 0.0 if total_inter == 0 else float((2 * total_inter + 1e-5) / (total_denom + 1e-5))
    per_class["average_micro_dice"] = float(np.mean(list(per_class.values())))
    return per_class


def _centroid(obj: PolygonObject) -> np.ndarray:
    return np.asarray(obj.centroid, dtype=np.float64)


def _prediction_tree(
    pred_objects: list[PolygonObject],
    pred_indices: list[int],
) -> tuple[KDTree | None, np.ndarray]:
    if not pred_indices:
        return None, np.asarray([], dtype=np.int64)
    coords = np.asarray([_centroid(pred_objects[idx]) for idx in pred_indices], dtype=np.float64)
    return KDTree(coords), np.asarray(pred_indices, dtype=np.int64)


def _nearby_prediction_candidates(
    gt: PolygonObject,
    pred_objects: list[PolygonObject],
    tree: KDTree | None,
    pred_indices: np.ndarray,
    used_pred: set[int],
    distance_threshold: float,
) -> list[tuple[int, float, float]]:
    if tree is None:
        return []
    local_indices, distances = tree.query_radius(
        _centroid(gt).reshape(1, -1),
        r=distance_threshold,
        return_distance=True,
    )
    candidates = []
    for local_idx, distance in zip(local_indices[0], distances[0]):
        pred_idx = int(pred_indices[int(local_idx)])
        distance = float(distance)
        if pred_idx in used_pred or distance >= distance_threshold:
            continue
        candidates.append((pred_idx, distance, pred_objects[pred_idx].score))
    return candidates


def _best_candidate(candidates: list[tuple[int, float, float]]) -> tuple[int, float, float]:
    return sorted(candidates, key=lambda x: (-x[2], x[1], x[0]))[0]


def match_nuclei_by_centroid(
    gt_objects: list[PolygonObject],
    pred_objects: list[PolygonObject],
    distance_threshold: float = 15.0,
) -> tuple[list[tuple[int, int, float]], set[int], set[int]]:
    by_class: dict[str, list[int]] = {}
    for idx, pred in enumerate(pred_objects):
        by_class.setdefault(pred.label, []).append(idx)
    trees_by_class = {
        label: _prediction_tree(pred_objects, indices)
        for label, indices in by_class.items()
    }

    matches: list[tuple[int, int, float]] = []
    used_pred: set[int] = set()
    used_gt: set[int] = set()
    for gt_idx, gt in enumerate(gt_objects):
        tree, pred_indices = trees_by_class.get(gt.label, (None, np.asarray([], dtype=np.int64)))
        candidates = _nearby_prediction_candidates(gt, pred_objects, tree, pred_indices, used_pred, distance_threshold)
        if not candidates:
            continue
        pred_idx, distance, _ = _best_candidate(candidates)
        used_gt.add(gt_idx)
        used_pred.add(pred_idx)
        matches.append((gt_idx, pred_idx, distance))
    return matches, used_gt, used_pred


def match_nuclei_class_agnostic(
    gt_objects: list[PolygonObject],
    pred_objects: list[PolygonObject],
    distance_threshold: float = 15.0,
) -> tuple[list[tuple[int, int, float]], set[int], set[int]]:
    tree, pred_indices = _prediction_tree(pred_objects, list(range(len(pred_objects))))
    matches: list[tuple[int, int, float]] = []
    used_pred: set[int] = set()
    used_gt: set[int] = set()
    for gt_idx, gt in enumerate(gt_objects):
        candidates = _nearby_prediction_candidates(
            gt,
            pred_objects,
            tree,
            pred_indices,
            used_pred,
            distance_threshold,
        )
        if not candidates:
            continue
        pred_idx, distance, _ = _best_candidate(candidates)
        used_gt.add(gt_idx)
        used_pred.add(pred_idx)
        matches.append((gt_idx, pred_idx, distance))
    return matches, used_gt, used_pred


def nuclei_scores_from_counts(counts: dict[str, dict[str, int]], classes: list[str]) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    micro_tp = micro_fp = micro_fn = 0
    active_classes = []
    for label in classes:
        label_counts = counts.get(label, {})
        tp = int(label_counts.get("TP", 0))
        fp = int(label_counts.get("FP", 0))
        fn = int(label_counts.get("FN", 0))
        micro_tp += tp
        micro_fp += fp
        micro_fn += fn
        if tp + fp + fn:
            active_classes.append(label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        result[label] = {"TP": tp, "FP": fp, "FN": fn, "precision": precision, "recall": recall, "f1": f1}

    micro_precision = micro_tp / (micro_tp + micro_fp) if micro_tp + micro_fp else 0.0
    micro_recall = micro_tp / (micro_tp + micro_fn) if micro_tp + micro_fn else 0.0
    micro_f1 = 2 * micro_precision * micro_recall / (micro_precision + micro_recall) if micro_precision + micro_recall else 0.0
    result["micro"] = {"precision": micro_precision, "recall": micro_recall, "f1": micro_f1}
    result["macro"] = {"f1": float(np.mean([result[label]["f1"] for label in active_classes])) if active_classes else 0.0}
    result["macro_all_configured"] = {"f1": float(np.mean([result[label]["f1"] for label in classes])) if classes else 0.0}
    return result


def nuclei_f1(
    gt_objects: list[PolygonObject],
    pred_objects: list[PolygonObject],
    classes: list[str] | None = None,
    distance_threshold: float = 15.0,
) -> dict[str, dict[str, float]]:
    matches, used_gt, used_pred = match_nuclei_by_centroid(gt_objects, pred_objects, distance_threshold)
    gt_count = Counter(obj.label for obj in gt_objects)
    pred_count = Counter(obj.label for obj in pred_objects)
    tp_count = Counter(gt_objects[gt_idx].label for gt_idx, _, _ in matches)
    if classes is None:
        classes = sorted(set(gt_count) | set(pred_count))
    counts = {
        label: {
            "TP": int(tp_count[label]),
            "FP": int(pred_count[label] - tp_count[label]),
            "FN": int(gt_count[label] - tp_count[label]),
        }
        for label in classes
    }
    return nuclei_scores_from_counts(counts, classes)


def confusion_matrix_by_centroid(
    gt_objects: list[PolygonObject],
    pred_objects: list[PolygonObject],
    classes: list[str],
    distance_threshold: float = 15.0,
) -> np.ndarray:
    matrix = np.zeros((len(classes), len(classes)), dtype=np.int64)
    class_to_idx = {label: idx for idx, label in enumerate(classes)}
    matches, _, _ = match_nuclei_class_agnostic(
        gt_objects, pred_objects, distance_threshold
    )
    for gt_idx, pred_idx, _ in matches:
        gt = gt_objects[gt_idx]
        pred = pred_objects[pred_idx]
        if gt.label in class_to_idx and pred.label in class_to_idx:
            matrix[class_to_idx[gt.label], class_to_idx[pred.label]] += 1
    return matrix


def evaluate_nuclei_files(gt_file: str | Path, pred_file: str | Path, classes: list[str] | None = None) -> dict[str, dict[str, float]]:
    gt_objects = read_geojson(gt_file)
    pred_objects = read_multiple_polygons(pred_file)
    return nuclei_f1(gt_objects, pred_objects, classes=classes)
