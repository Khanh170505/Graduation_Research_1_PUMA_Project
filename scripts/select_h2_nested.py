from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
import platform
from pathlib import Path
import time

import numpy as np
import pandas as pd
import sklearn

from puma_research.geojson_io import (
    PolygonObject,
    read_geojson,
    read_multiple_polygons,
    write_multiple_polygons,
)
from puma_research.h2_nested import (
    H2_FREEZE_SCHEMA,
    H2_GATE_GRID,
    H2_GATE_PARAMETER_ORDER,
    H2_SELECTION_SCHEMA,
    H2_VARIANTS,
    _development_gate_from_reports,
    apply_two_head_residual,
    feature_matrix,
    fit_two_head_logistic,
    predict_two_head_logistic,
    preflight_h2_output_paths,
    select_gate_candidate,
    validate_h2_dev_target_artifact,
    validate_h2_selection_artifact,
)
from puma_research.metrics import confusion_matrix_by_centroid
from puma_research.official_evaluator_adapter import (
    aggregate_nuclei_report_results,
    evaluate_nuclei_payload,
    load_exact_reference_coverage,
)
from puma_research.provenance import atomic_write_json, canonical_sha256, sha256_path
from puma_research.provenance_v2 import snapshot_path_manifest
from puma_research.protocol_registry import get_evaluator_spec


CLASSES = ["nuclei_tumor", "nuclei_lymphocyte", "nuclei_other"]
GRID = H2_GATE_GRID


def _payload(objects: list[PolygonObject]) -> dict[str, object]:
    return {
        "type": "Multiple polygons",
        "polygons": [
            {
                "name": obj.label,
                "score": float(obj.score),
                "path_points": [[float(x), float(y), 0.0] for x, y in obj.points],
            }
            for obj in objects
        ],
    }


def _evaluate(
    sample_ids: list[str],
    gt_by_sample: dict[str, list[PolygonObject]],
    predictions: dict[str, list[PolygonObject]],
    exact_reference_coverage: dict[str, object],
    *,
    include_confusion: bool = False,
) -> dict[str, object]:
    roi_results = []
    confusion = np.zeros((3, 3), dtype=np.int64)
    for sample_id in sample_ids:
        gt_objects = gt_by_sample[sample_id]
        pred_objects = predictions[sample_id]
        roi_results.append(
            evaluate_nuclei_payload(
                track=1,
                sample_id=sample_id,
                ground_truth_payload=_payload(gt_objects),
                prediction_payload=_payload(pred_objects),
                exact_reference_coverage=exact_reference_coverage,
            )
        )
        if include_confusion:
            confusion += confusion_matrix_by_centroid(
                gt_objects, pred_objects, CLASSES, distance_threshold=15.0
            )
    report = aggregate_nuclei_report_results(roi_results, CLASSES)
    result: dict[str, object] = {
        **report,
        "samples": len(sample_ids),
        "sample_ids": sample_ids,
        "per_sample": [
            {
                "sample_id": item["sample_id"],
                "counts": item["counts"],
                "scores": item["scores"],
            }
            for item in roi_results
        ],
    }
    if include_confusion:
        result["confusion_matrix"] = confusion.tolist()
    return result


def _summary(report: dict[str, object]) -> dict[str, float]:
    official = report["official_per_roi"]
    aggregate = report["aggregate_counts"]
    return {
        "macro_f1": float(official["macro_f1"]),
        "other_f1": float(official["f1_per_class"]["nuclei_other"]),
        "mean_roi_micro_f1": float(official["mean_roi_micro_f1"]),
        "aggregate_micro_f1": float(aggregate["micro"]["f1"]),
    }


def _objects_for_gate(
    source: list[PolygonObject],
    arrays: dict[str, np.ndarray],
    keep_probability: np.ndarray,
    class_probability: np.ndarray,
    params: dict[str, float],
) -> tuple[list[PolygonObject], dict[str, int]]:
    decision = apply_two_head_residual(
        source_label_index=arrays["source_label_index"],
        base_posterior=arrays["nuclei_posterior"],
        nuclei_entropy=arrays["nuclei_entropy"],
        tissue_entropy=arrays["tissue_entropy"],
        model_class_probability=class_probability,
        keep_probability=keep_probability,
        residual_lambda=params["residual_lambda"],
        nuclei_entropy_min=params["nuclei_entropy_min"],
        tissue_entropy_max=params["tissue_entropy_max"],
        proposal_margin_min=params["proposal_margin_min"],
        keep_threshold=params["keep_threshold"],
    )
    objects = [
        PolygonObject(
            label=CLASSES[int(decision["label_index"][index])],
            points=list(obj.points),
            score=float(obj.score),
            object_id=obj.object_id,
        )
        for index, obj in enumerate(source)
        if bool(decision["keep_mask"][index])
    ]
    return objects, {
        "relabel_count": int(decision["relabel_count"]),
        "drop_count": int(decision["drop_count"]),
    }


def _declare_snapshot_paths(
    manifest: dict[str, object], *, physical_root: Path, declared_root: Path
) -> tuple[dict[str, object], str]:
    entries = manifest["entries"]
    declared_entries = []
    for entry in entries:
        relative = Path(entry["path"]).resolve().relative_to(physical_root.resolve())
        declared_entries.append(
            {
                "logical_path": entry["logical_path"],
                "path": str((declared_root / relative).resolve(strict=False)),
                "sha256": entry["sha256"],
            }
        )
    declared = {"schema_version": manifest["schema_version"], "entries": declared_entries}
    return declared, canonical_sha256(declared)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inner-OOF selection and freeze for H2 Track-1 nested development."
    )
    parser.add_argument("--context-dir", required=True)
    parser.add_argument("--targets-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    context_root = Path(args.context_dir).resolve()
    targets_root = Path(args.targets_dir).resolve()
    output = Path(args.output_dir).resolve(strict=False)
    temporary = output.parent / f".{output.name}.{os.getpid()}.tmp"
    if output.exists() or temporary.exists():
        raise SystemExit("Refusing to overwrite H2 selection artifact")
    preflight_h2_output_paths(
        output, temporary, input_paths=[context_root, targets_root]
    )
    try:
        target_metadata = validate_h2_dev_target_artifact(targets_root)
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    if not Path(str(target_metadata["context_path"])).samefile(context_root):
        raise SystemExit("H2 selection context differs from target authority")
    sample_ids = list(target_metadata["sample_ids"])
    target_gt = target_metadata["ground_truth_inputs"]
    bound_input_paths = {
        "context": context_root,
        "targets": targets_root,
        "prepare": Path(str(target_metadata["prepare_path"])).resolve(),
        "base_prediction": Path(str(target_metadata["base_prediction_path"])).resolve(),
        "fold_manifest": Path(str(target_metadata["fold_manifest_path"])).resolve(),
        **{
            f"development_gt/{sample_id}": Path(str(evidence["path"])).resolve()
            for sample_id, evidence in target_gt.items()
        },
    }
    preflight_h2_output_paths(
        output, temporary, input_paths=list(bound_input_paths.values())
    )
    input_hashes_before = {
        logical: sha256_path(path) for logical, path in bound_input_paths.items()
    }
    prepare_metadata = json.loads(
        (Path(str(target_metadata["prepare_path"])) / "prepare_metadata.json").read_text(
            encoding="utf-8"
        )
    )
    split = json.loads(
        Path(str(prepare_metadata["split_manifest_path"])).read_text(encoding="utf-8")
    )
    inner_fold_by_sample = {
        str(row["sample_id"]): int(row["inner_fold"])
        for row in split["rows"]
        if row["role"] == "development"
    }
    if set(inner_fold_by_sample) != set(sample_ids):
        raise SystemExit("H2 selection inner-fold coverage mismatch")
    context_arrays: dict[str, dict[str, np.ndarray]] = {}
    target_arrays: dict[str, dict[str, np.ndarray]] = {}
    source_objects: dict[str, list[PolygonObject]] = {}
    gt_by_sample: dict[str, list[PolygonObject]] = {}
    prediction_root = Path(str(target_metadata["base_prediction_path"]))
    for sample_id in sample_ids:
        with np.load(
            context_root / f"{sample_id}_nuclei_context_features.npz",
            allow_pickle=False,
        ) as archive:
            context_arrays[sample_id] = {
                name: np.asarray(archive[name]) for name in archive.files
            }
        with np.load(
            targets_root / f"{sample_id}_targets.npz", allow_pickle=False
        ) as archive:
            target_arrays[sample_id] = {
                name: np.asarray(archive[name]) for name in archive.files
            }
        source_objects[sample_id] = read_multiple_polygons(
            prediction_root / f"{sample_id}_nuclei.json"
        )
        gt_by_sample[sample_id] = read_geojson(
            target_gt[sample_id]["path"], collapse_track=1
        )
    exact_coverage = load_exact_reference_coverage(Path(".").resolve(), 1)
    base_report = _evaluate(
        sample_ids,
        gt_by_sample,
        source_objects,
        exact_coverage,
        include_confusion=True,
    )
    base_summary = _summary(base_report)

    oof_probabilities: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    feature_names_by_variant: dict[str, list[str]] = {}
    full_models: dict[str, dict[str, object]] = {}
    for variant in H2_VARIANTS:
        per_sample: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for inner_fold in range(4):
            train_ids = [sid for sid in sample_ids if inner_fold_by_sample[sid] != inner_fold]
            valid_ids = [sid for sid in sample_ids if inner_fold_by_sample[sid] == inner_fold]
            train_features = []
            train_keep = []
            train_classes = []
            names = None
            for sample_id in train_ids:
                matrix, current_names = feature_matrix(context_arrays[sample_id], variant)
                if names is None:
                    names = current_names
                elif names != current_names:
                    raise SystemExit("H2 selection feature order changed")
                train_features.append(matrix)
                train_keep.append(target_arrays[sample_id]["keep_target"])
                train_classes.append(target_arrays[sample_id]["class_target"])
            model = fit_two_head_logistic(
                np.concatenate(train_features),
                feature_names=names,
                keep_target=np.concatenate(train_keep),
                class_target=np.concatenate(train_classes),
            )
            for sample_id in valid_ids:
                matrix, current_names = feature_matrix(context_arrays[sample_id], variant)
                per_sample[sample_id] = predict_two_head_logistic(
                    model, matrix, feature_names=current_names
                )
        if set(per_sample) != set(sample_ids):
            raise SystemExit("H2 selection failed to produce complete inner-OOF probabilities")
        oof_probabilities[variant] = per_sample
        all_features = []
        all_keep = []
        all_classes = []
        names = None
        for sample_id in sample_ids:
            matrix, current_names = feature_matrix(context_arrays[sample_id], variant)
            names = current_names if names is None else names
            all_features.append(matrix)
            all_keep.append(target_arrays[sample_id]["keep_target"])
            all_classes.append(target_arrays[sample_id]["class_target"])
        feature_names_by_variant[variant] = list(names)
        full_models[variant] = fit_two_head_logistic(
            np.concatenate(all_features),
            feature_names=names,
            keep_target=np.concatenate(all_keep),
            class_target=np.concatenate(all_classes),
        )
        print(f"{variant}: inner-OOF and full refit complete")

    sweep_rows: list[dict[str, object]] = []
    selected: dict[str, dict[str, object]] = {}
    selected_reports: dict[str, object] = {"BASE": base_report}
    selected_predictions: dict[str, dict[str, list[PolygonObject]]] = {
        "BASE": source_objects
    }
    selected_stats: dict[str, object] = {}
    report_cache: dict[tuple[object, ...], tuple[dict[str, object], dict[str, int]]] = {}
    for variant in H2_VARIANTS:
        tissue_thresholds = GRID["tissue_entropy_max"] if variant in {"N_U", "N_U_M"} else [1.0]
        candidate_rows = []
        for residual_lambda in GRID["residual_lambda"]:
            for nuclei_entropy_min in GRID["nuclei_entropy_min"]:
                for tissue_entropy_max in tissue_thresholds:
                    for proposal_margin_min in GRID["proposal_margin_min"]:
                        for keep_threshold in GRID["keep_threshold"]:
                            params = {
                                "residual_lambda": residual_lambda,
                                "nuclei_entropy_min": nuclei_entropy_min,
                                "tissue_entropy_max": tissue_entropy_max,
                                "proposal_margin_min": proposal_margin_min,
                                "keep_threshold": keep_threshold,
                            }
                            predictions: dict[str, list[PolygonObject]] = {}
                            relabels = drops = 0
                            for sample_id in sample_ids:
                                keep_probability, class_probability = oof_probabilities[variant][sample_id]
                                predictions[sample_id], stats = _objects_for_gate(
                                    source_objects[sample_id],
                                    context_arrays[sample_id],
                                    keep_probability,
                                    class_probability,
                                    params,
                                )
                                relabels += stats["relabel_count"]
                                drops += stats["drop_count"]
                            report = _evaluate(
                                sample_ids, gt_by_sample, predictions, exact_coverage
                            )
                            summary = _summary(report)
                            row = {
                                "variant": variant,
                                **params,
                                **summary,
                                "relabel_count": relabels,
                                "drop_count": drops,
                            }
                            sweep_rows.append(row)
                            candidate = {**params, **{key: summary[key] for key in ("macro_f1", "other_f1", "mean_roi_micro_f1")}}
                            candidate_rows.append(candidate)
                            key = (variant, *(params[name] for name in H2_GATE_PARAMETER_ORDER))
                            report_cache[key] = (report, {"relabel_count": relabels, "drop_count": drops})
        chosen = select_gate_candidate(
            candidate_rows,
            base_mean_roi_micro_f1=base_summary["mean_roi_micro_f1"],
        )
        params = {name: float(chosen[name]) for name in H2_GATE_PARAMETER_ORDER}
        key = (variant, *(params[name] for name in H2_GATE_PARAMETER_ORDER))
        chosen_report, chosen_stats = report_cache[key]
        # Recompute selected rows with confusion only once.
        chosen_predictions = {}
        for sample_id in sample_ids:
            keep_probability, class_probability = oof_probabilities[variant][sample_id]
            chosen_predictions[sample_id], _ = _objects_for_gate(
                source_objects[sample_id], context_arrays[sample_id], keep_probability, class_probability, params
            )
        selected_reports[variant] = _evaluate(
            sample_ids, gt_by_sample, chosen_predictions, exact_coverage, include_confusion=True
        )
        selected_predictions[variant] = chosen_predictions
        selected_stats[variant] = chosen_stats
        selected[variant] = {"parameters": params, "summary": _summary(chosen_report)}
        print(f"{variant}: selected {params} macro={chosen['macro_f1']:.6f}")

    development_gate = _development_gate_from_reports(selected_reports, CLASSES)

    input_hashes_after = {
        logical: sha256_path(path) for logical, path in bound_input_paths.items()
    }
    if input_hashes_after != input_hashes_before:
        raise SystemExit("An H2 selection input changed during inner-OOF fitting")
    if output.exists() or temporary.exists():
        raise SystemExit("H2 selection output appeared during fitting")
    temporary.mkdir(parents=True, exist_ok=False)
    probability_root = temporary / "inner_oof_probabilities"
    probability_files = {}
    for variant, per_sample in oof_probabilities.items():
        for sample_id, (keep_probability, class_probability) in per_sample.items():
            path = probability_root / variant / f"{sample_id}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                path,
                keep_probability=keep_probability,
                class_probability=class_probability,
            )
            probability_files[f"{variant}/{sample_id}"] = {
                "path": str((output / "inner_oof_probabilities" / variant / path.name).resolve(strict=False)),
                "sha256": sha256_path(path),
                "rows": len(keep_probability),
            }
    model_files = {}
    for variant, model in full_models.items():
        path = temporary / "models" / f"{variant}.json"
        atomic_write_json(path, model)
        model_files[variant] = {
            "path": str((output / "models" / path.name).resolve(strict=False)),
            "sha256": sha256_path(path),
        }
    pd.DataFrame(sweep_rows).to_csv(temporary / "inner_oof_sweep.csv", index=False)
    selected_prediction_files = {}
    for variant, by_sample in selected_predictions.items():
        for sample_id, objects in by_sample.items():
            path = temporary / "selected_predictions" / variant / f"{sample_id}_nuclei.json"
            write_multiple_polygons(path, objects)
            selected_prediction_files[f"{variant}/{sample_id}"] = {
                "path": str(
                    (
                        output
                        / "selected_predictions"
                        / variant
                        / f"{sample_id}_nuclei.json"
                    ).resolve(strict=False)
                ),
                "sha256": sha256_path(path),
                "objects": len(objects),
            }
    evaluator = get_evaluator_spec("nuclei", track=1)
    reports_payload = {
        "schema_version": "puma_h2_inner_oof_reports_v1",
        "score_scope": "fold0_nested_development_inner_oof",
        "base_prediction_id": "nuclei_composite_track1_fold0_sampler_shuffle_full",
        "sample_ids": sample_ids,
        "class_order": CLASSES,
        "evaluator_revision": evaluator.evaluator_revision,
        "metric_schema_version": evaluator.metric_schema_version,
        "upstream_repository_url": evaluator.repository_url,
        "upstream_commit": evaluator.upstream_commit,
        "evaluator_source_sha256": evaluator.source_sha256,
        "exact_reference_coverage": dict(exact_coverage),
        "reports": selected_reports,
        "selection_stats": selected_stats,
    }
    atomic_write_json(temporary / "selected_reports.json", reports_payload)
    repo = Path(__file__).resolve().parents[1]
    physical_code = temporary / "provenance" / "code"
    declared_code = output / "provenance" / "code"
    physical_manifest, _ = snapshot_path_manifest(
        {
            "select_h2_nested": Path(__file__),
            "geojson_io": repo / "src/puma_research/geojson_io.py",
            "h2_nested": repo / "src/puma_research/h2_nested.py",
            "instance_export": repo / "src/puma_research/instance_export.py",
            "labels": repo / "src/puma_research/labels.py",
            "metrics": repo / "src/puma_research/metrics.py",
            "nuclei_context": repo / "src/puma_research/nuclei_context.py",
            "nuclei_instance_targets": repo / "src/puma_research/nuclei_instance_targets.py",
            "official_evaluator_adapter": repo / "src/puma_research/official_evaluator_adapter.py",
            "path_identity": repo / "src/puma_research/path_identity.py",
            "protocol_registry": repo / "src/puma_research/protocol_registry.py",
            "provenance": repo / "src/puma_research/provenance.py",
            "provenance_v2": repo / "src/puma_research/provenance_v2.py",
        },
        physical_code,
    )
    code_manifest, code_fingerprint = _declare_snapshot_paths(
        physical_manifest, physical_root=physical_code, declared_root=declared_code
    )
    freeze = {
        "schema_version": H2_FREEZE_SCHEMA,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "score_scope": "fold0_nested_confirmation",
        "confirmation_ground_truth_opened": False,
        "confirmation_consumed": False,
        "confirmation_allowed": development_gate["confirmation_allowed"],
        "development_gate": development_gate,
        "selected_variants": selected,
        "model_files": model_files,
        "feature_names": feature_names_by_variant,
        "parameter_order": list(H2_GATE_PARAMETER_ORDER),
        "grid": GRID,
        "fixed_model": {
            "C": 1.0,
            "class_weight": "balanced",
            "solver": "lbfgs",
            "tol": 0.0001,
            "max_iter": 5000,
            "seed": 2026,
        },
        "base_prediction_id": "nuclei_composite_track1_fold0_sampler_shuffle_full",
        "context_path": str(context_root),
        "context_sha256": sha256_path(context_root),
        "targets_path": str(targets_root),
        "targets_sha256": sha256_path(targets_root),
        "selected_reports_sha256": sha256_path(
            temporary / "selected_reports.json"
        ),
    }
    atomic_write_json(temporary / "freeze_manifest.json", freeze)
    selection_metadata = {
        "schema_version": H2_SELECTION_SCHEMA,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "score_scope": "fold0_nested_confirmation",
        "experimental_role": "inner_oof_selection",
        "fold": 0,
        "track": 1,
        "sample_ids": sample_ids,
        "inner_fold_by_sample": inner_fold_by_sample,
        "confirmation_ground_truth_opened": False,
        "confirmation_consumed": False,
        "input_validation_completed_before_fit": True,
        "input_hashes_unchanged": True,
        "context_path": str(context_root),
        "context_sha256": sha256_path(context_root),
        "targets_path": str(targets_root),
        "targets_sha256": sha256_path(targets_root),
        "target_metadata_sha256": sha256_path(targets_root / "target_metadata.json"),
        "bound_input_hashes": input_hashes_before,
        "probability_files": probability_files,
        "model_files": model_files,
        "selected_prediction_files": selected_prediction_files,
        "sweep_path": str((output / "inner_oof_sweep.csv").resolve(strict=False)),
        "sweep_sha256": sha256_path(temporary / "inner_oof_sweep.csv"),
        "selected_reports_path": str((output / "selected_reports.json").resolve(strict=False)),
        "selected_reports_sha256": sha256_path(temporary / "selected_reports.json"),
        "freeze_manifest_path": str((output / "freeze_manifest.json").resolve(strict=False)),
        "freeze_manifest_sha256": sha256_path(temporary / "freeze_manifest.json"),
        "code_provenance_root": str(declared_code.resolve(strict=False)),
        "code_manifest": code_manifest,
        "code_fingerprint": code_fingerprint,
        "execution": {
            "device": "cpu",
            "gpu_name": None,
            "peak_cuda_memory_mb": 0.0,
            "python_version": platform.python_version(),
            "sklearn_version": sklearn.__version__,
            "seed": 2026,
        },
        "runtime_seconds": time.perf_counter() - started,
        "runtime_scope": "producer_before_deep_artifact_validation",
    }
    atomic_write_json(temporary / "selection_metadata.json", selection_metadata)
    validate_h2_selection_artifact(
        temporary,
        declared_selection_dir=output,
        validate_inputs_live=False,
    )
    temporary.replace(output)
    validate_h2_selection_artifact(
        output,
        validate_inputs_live=False,
        deep_replay=False,
    )
    print(json.dumps(development_gate, indent=2))
    print(output / "freeze_manifest.json")


if __name__ == "__main__":
    main()
