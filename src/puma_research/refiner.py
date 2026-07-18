from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / max(float(temperature), 1e-6)
    scaled = scaled - scaled.max(axis=-1, keepdims=True)
    exp = np.exp(scaled)
    return exp / np.clip(exp.sum(axis=-1, keepdims=True), 1e-12, None)


def build_tissue_prior(
    instances_csv: str | Path,
    output_json: str | Path,
    class_column: str = "gt_class",
    tissue_column: str = "tissue_label",
    smoothing: float = 1.0,
) -> dict[str, dict[str, float]]:
    df = pd.read_csv(instances_csv)
    classes = sorted(df[class_column].dropna().unique())
    tissues = sorted(df[tissue_column].dropna().unique())
    prior: dict[str, dict[str, float]] = {}
    for tissue in tissues:
        sub = df[df[tissue_column] == tissue]
        denom = len(sub) + smoothing * len(classes)
        prior[str(tissue)] = {
            str(cls): float(((sub[class_column] == cls).sum() + smoothing) / denom)
            for cls in classes
        }
    Path(output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(output_json).write_text(json.dumps(prior, indent=2), encoding="utf-8")
    return prior


def apply_tissue_prior(
    probs: np.ndarray,
    classes: list[str],
    tissue_labels: list[str | int],
    prior: dict[str, dict[str, float]],
    strength: float = 0.35,
) -> np.ndarray:
    out = probs.astype(np.float64).copy()
    for i, tissue in enumerate(tissue_labels):
        tissue_prior = prior.get(str(tissue))
        if not tissue_prior:
            continue
        p = np.asarray([tissue_prior.get(cls, 1.0 / len(classes)) for cls in classes], dtype=np.float64)
        p = p / np.clip(p.sum(), 1e-12, None)
        out[i] = (1.0 - strength) * out[i] + strength * p
    return out / np.clip(out.sum(axis=1, keepdims=True), 1e-12, None)


def graph_smooth_probs(
    xy: np.ndarray,
    probs: np.ndarray,
    k: int = 8,
    radius: float = 80.0,
    strength: float = 0.15,
) -> np.ndarray:
    if len(xy) == 0:
        return probs
    out = probs.astype(np.float64).copy()
    for i, point in enumerate(xy):
        dist = np.linalg.norm(xy - point[None, :], axis=1)
        order = np.argsort(dist)
        neighbors = [j for j in order[1 : k + 1] if dist[j] <= radius]
        if not neighbors:
            continue
        weights = np.exp(-dist[neighbors] / max(radius, 1e-6))
        neighbor_mean = (probs[neighbors] * weights[:, None]).sum(axis=0) / np.clip(weights.sum(), 1e-12, None)
        out[i] = (1.0 - strength) * out[i] + strength * neighbor_mean
    return out / np.clip(out.sum(axis=1, keepdims=True), 1e-12, None)


def refine_instances(
    instances_csv: str | Path,
    prior_json: str | Path,
    output_csv: str | Path,
    classes: list[str],
    tissue_column: str = "tissue_label",
    x_column: str = "x",
    y_column: str = "y",
    prior_strength: float = 0.35,
    graph_strength: float = 0.15,
    graph_k: int = 8,
    graph_radius: float = 80.0,
) -> pd.DataFrame:
    df = pd.read_csv(instances_csv)
    prob_columns = [f"prob_{cls}" for cls in classes]
    missing = [col for col in prob_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing probability columns: {missing}")
    probs = df[prob_columns].to_numpy(dtype=np.float64)
    probs = probs / np.clip(probs.sum(axis=1, keepdims=True), 1e-12, None)
    prior = json.loads(Path(prior_json).read_text(encoding="utf-8"))
    probs = apply_tissue_prior(probs, classes, df[tissue_column].astype(str).tolist(), prior, strength=prior_strength)

    refined = []
    for _, group in df.assign(_row=np.arange(len(df))).groupby("sample_id", sort=False):
        idx = group["_row"].to_numpy()
        xy = group[[x_column, y_column]].to_numpy(dtype=np.float64)
        refined.append((idx, graph_smooth_probs(xy, probs[idx], k=graph_k, radius=graph_radius, strength=graph_strength)))
    for idx, values in refined:
        probs[idx] = values

    for ci, cls in enumerate(classes):
        df[f"refined_prob_{cls}"] = probs[:, ci]
    labels = np.asarray(classes)[probs.argmax(axis=1)]
    df["refined_class"] = labels
    df["refined_score"] = probs.max(axis=1)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    return df
