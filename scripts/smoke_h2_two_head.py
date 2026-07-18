from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np

from puma_research.h2_nested import (
    feature_matrix,
    fit_two_head_logistic,
    predict_two_head_logistic,
    validate_h2_cached_smoke_inputs,
)
from puma_research.provenance import atomic_write_json, sha256_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Four-ROI real-data smoke for H2 two-head logistic.")
    parser.add_argument("--context-dir", required=True)
    parser.add_argument("--targets-dir", required=True)
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()
    output = Path(args.output_json)
    if output.exists():
        raise SystemExit("Refusing to overwrite H2 smoke report")
    context = Path(args.context_dir).resolve()
    targets = Path(args.targets_dir).resolve()
    target_metadata_path = targets / "target_metadata.json"
    metadata = json.loads(target_metadata_path.read_text(encoding="utf-8"))
    sample_ids = list(metadata["sample_ids"][:4])
    if len(sample_ids) != 4:
        raise SystemExit("H2 smoke requires four development samples")
    try:
        validate_h2_cached_smoke_inputs(
            context_dir=context,
            targets_dir=targets,
            sample_ids=sample_ids,
            output_path=output,
        )
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    features = []
    keep_targets = []
    class_targets = []
    sample_slices: dict[str, tuple[int, int]] = {}
    names = None
    cursor = 0
    for sample_id in sample_ids:
        with np.load(context / f"{sample_id}_nuclei_context_features.npz", allow_pickle=False) as archive:
            arrays = {name: np.asarray(archive[name]) for name in archive.files}
        matrix, current_names = feature_matrix(arrays, "N_U_M")
        with np.load(targets / f"{sample_id}_targets.npz", allow_pickle=False) as archive:
            keep = np.asarray(archive["keep_target"])
            classes = np.asarray(archive["class_target"])
        features.append(matrix)
        keep_targets.append(keep)
        class_targets.append(classes)
        sample_slices[sample_id] = (cursor, cursor + len(matrix))
        cursor += len(matrix)
        if names is None:
            names = current_names
        elif names != current_names:
            raise SystemExit("H2 smoke feature names changed between samples")
    x = np.concatenate(features)
    keep = np.concatenate(keep_targets)
    classes = np.concatenate(class_targets)
    validation_id = sample_ids[-1]
    validation_start, validation_end = sample_slices[validation_id]
    train_mask = np.ones(len(x), dtype=bool)
    train_mask[validation_start:validation_end] = False
    started = time.perf_counter()
    model = fit_two_head_logistic(
        x[train_mask],
        feature_names=names,
        keep_target=keep[train_mask],
        class_target=classes[train_mask],
    )
    keep_probability, class_probability = predict_two_head_logistic(
        model,
        x[~train_mask],
        feature_names=names,
    )
    validation_keep = keep[~train_mask].astype(bool)
    report = {
        "schema_version": "puma_h2_two_head_smoke_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "diagnostic_only": True,
        "confirmation_ground_truth_opened": False,
        "variant": "N_U_M",
        "train_sample_ids": sample_ids[:-1],
        "validation_sample_ids": [validation_id],
        "training_nodes": int(train_mask.sum()),
        "validation_nodes": int((~train_mask).sum()),
        "keep_accuracy": float(
            ((keep_probability >= 0.5) == validation_keep).mean()
        ),
        "matched_class_accuracy": float(
            (
                class_probability[validation_keep].argmax(axis=1)
                == classes[~train_mask][validation_keep]
            ).mean()
        ),
        "finite_probabilities": bool(
            np.isfinite(keep_probability).all()
            and np.isfinite(class_probability).all()
        ),
        "runtime_seconds": time.perf_counter() - started,
        "context_path": str(context),
        "context_metadata_sha256": sha256_path(context / "feature_metadata.json"),
        "targets_path": str(targets),
        "target_metadata_sha256": sha256_path(target_metadata_path),
    }
    atomic_write_json(output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
