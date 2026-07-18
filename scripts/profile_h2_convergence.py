from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import time

import numpy as np
import sklearn

from puma_research.h2_nested import (
    H2_VARIANTS,
    feature_matrix,
    fit_two_head_logistic,
    validate_h2_dev_target_artifact,
)
from puma_research.path_identity import same_path
from puma_research.provenance import atomic_write_json, sha256_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Development-only convergence audit for the amended H2 contract."
    )
    parser.add_argument("--context-dir", required=True)
    parser.add_argument("--targets-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    context_root = Path(args.context_dir).resolve()
    targets_root = Path(args.targets_dir).resolve()
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise SystemExit("Refusing to overwrite H2 convergence audit")
    target_metadata = validate_h2_dev_target_artifact(targets_root)
    if not same_path(str(target_metadata["context_path"]), context_root):
        raise SystemExit("H2 convergence context differs from target authority")
    prepare_metadata = json.loads(
        (
            Path(str(target_metadata["prepare_path"])) / "prepare_metadata.json"
        ).read_text(encoding="utf-8")
    )
    split = json.loads(
        Path(str(prepare_metadata["split_manifest_path"])).read_text(
            encoding="utf-8"
        )
    )
    sample_ids = list(target_metadata["sample_ids"])
    inner_fold = {
        str(row["sample_id"]): int(row["inner_fold"])
        for row in split["rows"]
        if row["role"] == "development"
    }
    if set(inner_fold) != set(sample_ids):
        raise SystemExit("H2 convergence inner-fold coverage mismatch")
    context: dict[str, dict[str, np.ndarray]] = {}
    targets: dict[str, dict[str, np.ndarray]] = {}
    for sample_id in sample_ids:
        with np.load(
            context_root / f"{sample_id}_nuclei_context_features.npz",
            allow_pickle=False,
        ) as archive:
            context[sample_id] = {
                name: np.asarray(archive[name]) for name in archive.files
            }
        with np.load(
            targets_root / f"{sample_id}_targets.npz", allow_pickle=False
        ) as archive:
            targets[sample_id] = {
                name: np.asarray(archive[name]) for name in archive.files
            }
    fits: list[dict[str, object]] = []
    for variant in H2_VARIANTS:
        for held_out in (0, 1, 2, 3, None):
            train_ids = (
                sample_ids
                if held_out is None
                else [sid for sid in sample_ids if inner_fold[sid] != held_out]
            )
            features: list[np.ndarray] = []
            keep: list[np.ndarray] = []
            classes: list[np.ndarray] = []
            names: list[str] | None = None
            for sample_id in train_ids:
                matrix, current_names = feature_matrix(context[sample_id], variant)
                if names is None:
                    names = current_names
                elif names != current_names:
                    raise SystemExit("H2 convergence feature order changed")
                features.append(matrix)
                keep.append(targets[sample_id]["keep_target"])
                classes.append(targets[sample_id]["class_target"])
            model = fit_two_head_logistic(
                np.concatenate(features),
                feature_names=names,
                keep_target=np.concatenate(keep),
                class_target=np.concatenate(classes),
            )
            fits.append(
                {
                    "variant": variant,
                    "fit_role": "full_refit" if held_out is None else "inner_fold",
                    "held_out_inner_fold": held_out,
                    "training_samples": len(train_ids),
                    "training_nodes": model["training_nodes"],
                    "matched_training_nodes": model["matched_training_nodes"],
                    "optimizer_iterations": model["optimizer_iterations"],
                }
            )
            print(f"{variant} held_out={held_out}: {model['optimizer_iterations']}")
    repo = Path(__file__).resolve().parents[1]
    report = {
        "schema_version": "puma_h2_convergence_audit_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experimental_role": "development_only_numerical_contract_audit",
        "fold": 0,
        "track": 1,
        "development_samples": 28,
        "confirmation_ground_truth_opened": False,
        "confirmation_consumed": False,
        "selection_metrics_computed": False,
        "contract": {
            "C": 1.0,
            "class_weight": "balanced",
            "solver": "lbfgs",
            "tol": 0.0001,
            "max_iter": 5000,
            "seed": 2026,
            "convergence_warning_policy": "fail_closed",
        },
        "fits": fits,
        "fits_total": len(fits),
        "all_converged": all(
            bool(fit["optimizer_iterations"]["converged"]) for fit in fits
        ),
        "max_keep_iterations": max(
            int(fit["optimizer_iterations"]["keep"]) for fit in fits
        ),
        "max_class_iterations": max(
            int(fit["optimizer_iterations"]["class"]) for fit in fits
        ),
        "context_path": str(context_root),
        "context_sha256": sha256_path(context_root),
        "targets_path": str(targets_root),
        "targets_sha256": sha256_path(targets_root),
        "code": {
            "profile_h2_convergence": sha256_path(Path(__file__)),
            "h2_nested": sha256_path(repo / "src/puma_research/h2_nested.py"),
        },
        "execution": {
            "device": "cpu",
            "gpu_name": None,
            "peak_cuda_memory_mb": 0.0,
            "python_version": platform.python_version(),
            "sklearn_version": sklearn.__version__,
        },
        "runtime_seconds": time.perf_counter() - started,
    }
    if len(fits) != 25 or not report["all_converged"]:
        raise SystemExit("H2 convergence audit failed")
    atomic_write_json(output, report)
    print(output)


if __name__ == "__main__":
    main()
