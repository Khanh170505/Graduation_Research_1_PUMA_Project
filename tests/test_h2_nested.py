from __future__ import annotations

import numpy as np
import pandas as pd
import json
from pathlib import Path

from puma_research.geojson_io import PolygonObject
from puma_research.h2_nested import (
    H2_GATE_GRID,
    H2_SPLIT_SCHEMA,
    H2_SPLIT_SALT,
    _development_gate_from_reports,
    _recompute_h2_sweep_summary_local,
    apply_two_head_residual,
    build_nested_split,
    feature_matrix,
    fit_two_head_logistic,
    expected_snapshot_directories,
    preflight_h2_output_paths,
    predict_two_head_logistic,
    select_gate_candidate,
    split_rows_frame,
    validate_dev_target_arrays,
    validate_dev_target_relational_bindings,
    validate_h2_cached_smoke_inputs,
)
from puma_research.official_evaluator_adapter import (
    _features,
    aggregate_nuclei_report_results,
    evaluate_nuclei_payload,
    load_exact_reference_coverage,
)
from puma_research.provenance import sha256_path
from puma_research.provenance_v2 import snapshot_path_manifest


def _sample_ids() -> list[str]:
    return [
        *(f"training_set_metastatic_roi_{index:03d}" for index in range(1, 22)),
        *(f"training_set_primary_roi_{index:03d}" for index in range(1, 22)),
    ]


def test_nested_split_is_fixed_stratified_and_confirmation_has_no_inner_fold() -> None:
    rows = build_nested_split(_sample_ids())

    assert H2_SPLIT_SCHEMA == "puma_h2_fold0_dev_confirmation_v1"
    assert H2_SPLIT_SALT == "puma_h2_fold0_dev_confirmation_v1"
    assert len(rows) == 42
    by_role = {role: [row for row in rows if row["role"] == role] for role in ("development", "confirmation")}
    assert len(by_role["development"]) == 28
    assert len(by_role["confirmation"]) == 14
    for stratum in ("metastatic", "primary"):
        assert sum(row["stratum"] == stratum for row in by_role["development"]) == 14
        assert sum(row["stratum"] == stratum for row in by_role["confirmation"]) == 7
    assert {row["inner_fold"] for row in by_role["development"]} == {0, 1, 2, 3}
    assert all(row["inner_fold"] is None for row in by_role["confirmation"])
    assert rows == build_nested_split(list(reversed(_sample_ids())))


def test_split_csv_frame_preserves_confirmation_blanks_without_nan() -> None:
    rows = build_nested_split(_sample_ids())
    frame = split_rows_frame(rows)
    confirmation = frame[frame["role"] == "confirmation"]

    assert set(confirmation["inner_fold"]) == {""}
    assert set(confirmation["inner_digest_sha256"]) == {""}
    assert not frame.astype(str).apply(lambda column: column.str.lower().eq("nan")).any().any()


def test_feature_variants_add_only_declared_context() -> None:
    arrays = {
        "source_label_index": np.asarray([0, 2], dtype=np.uint8),
        "nuclei_posterior": np.asarray([[0.7, 0.2, 0.1], [0.2, 0.2, 0.6]], dtype=np.float32),
        "nuclei_entropy": np.asarray([0.5, 0.8], dtype=np.float32),
        "nuclei_margin": np.asarray([0.5, 0.4], dtype=np.float32),
        "nuclei_max_probability": np.asarray([0.7, 0.6], dtype=np.float32),
        "nuclei_source_label_probability": np.asarray([0.7, 0.6], dtype=np.float32),
        "appearance_embedding": np.zeros((2, 128), dtype=np.float16),
        "morphology": np.ones((2, 5), dtype=np.float32),
        "tissue_posterior": np.asarray(
            [[0.0, 0.8, 0.0, 0.2, 0.0, 0.0], [0.0, 0.1, 0.0, 0.9, 0.0, 0.0]],
            dtype=np.float32,
        ),
        "tissue_entropy": np.asarray([0.2, 0.1], dtype=np.float32),
        "tissue_confidence": np.asarray([0.8, 0.9], dtype=np.float32),
    }

    assert feature_matrix(arrays, "N")[0].shape == (2, 138)
    assert feature_matrix(arrays, "N_H")[0].shape == (2, 144)
    assert feature_matrix(arrays, "N_U")[0].shape == (2, 146)
    assert feature_matrix(arrays, "N_M")[0].shape == (2, 143)
    assert feature_matrix(arrays, "N_U_M")[0].shape == (2, 151)


def test_dev_target_contract_separates_false_positive_from_class_target() -> None:
    arrays = {
        "polygon_index": np.asarray([0, 1, 2], dtype=np.int32),
        "keep_target": np.asarray([1, 1, 0], dtype=np.uint8),
        "class_target": np.asarray([0, 2, -1], dtype=np.int8),
        "matched_distance": np.asarray([1.0, 14.999, np.nan], dtype=np.float32),
        "base_correct": np.asarray([1, 0, 0], dtype=np.uint8),
    }
    validate_dev_target_arrays(
        arrays,
        source_label_index=np.asarray([0, 1, 2], dtype=np.uint8),
    )

    arrays["class_target"][2] = 2
    with np.testing.assert_raises_regex(ValueError, "unmatched"):
        validate_dev_target_arrays(
            arrays,
            source_label_index=np.asarray([0, 1, 2], dtype=np.uint8),
        )


def test_dev_target_relations_reject_context_and_gt_path_substitution(tmp_path) -> None:
    context = tmp_path / "context"
    prediction = tmp_path / "prediction"
    prepare_dir = tmp_path / "prepare"
    fold = tmp_path / "folds.csv"
    gt = tmp_path / "dev.geojson"
    for path in (context, prediction, prepare_dir):
        path.mkdir()
    (context / "feature_metadata.json").write_text("{}", encoding="utf-8")
    (prepare_dir / "prepare_metadata.json").write_text("{}", encoding="utf-8")
    fold.write_text("sample_id,nuclei_geojson\ndev," + str(gt) + "\n", encoding="utf-8")
    gt.write_text("{}", encoding="utf-8")
    prepare = {
        "context_path": str(context),
        "context_sha256": "context-sha",
        "base_prediction_path": str(prediction),
        "base_prediction_sha256": "prediction-sha",
        "fold_manifest_path": str(fold),
        "fold_manifest_sha256": "fold-sha",
    }
    context_metadata = {
        "context_path": str(context),
        "prediction_path": str(prediction),
        "prediction_sha256": "prediction-sha",
        "fold_manifest_path": str(fold),
        "fold_manifest_sha256": "fold-sha",
    }
    # The relational helper computes the context-directory hash live.
    prepare["context_sha256"] = sha256_path(context)
    target = {
        **prepare,
        "prepare_path": str(prepare_dir),
        "prepare_metadata_path": str(prepare_dir / "prepare_metadata.json"),
        "prepare_metadata_sha256": sha256_path(prepare_dir / "prepare_metadata.json"),
        "context_metadata_path": str(context / "feature_metadata.json"),
        "context_metadata_sha256": sha256_path(context / "feature_metadata.json"),
    }
    frame = pd.DataFrame(
        [{"sample_id": "dev", "nuclei_geojson": str(gt)}]
    )
    evidence = {"dev": {"path": str(gt), "sha256": sha256_path(gt)}}
    validate_dev_target_relational_bindings(
        target=target,
        prepare=prepare,
        context=context_metadata,
        fold_frame=frame,
        ground_truth_inputs=evidence,
        development_sample_ids=["dev"],
    )

    substituted = {"dev": {"path": str(tmp_path / "other.geojson"), "sha256": "x"}}
    with np.testing.assert_raises_regex(ValueError, "GT path"):
        validate_dev_target_relational_bindings(
            target=target,
            prepare=prepare,
            context=context_metadata,
            fold_frame=frame,
            ground_truth_inputs=substituted,
            development_sample_ids=["dev"],
        )
    bad_target = dict(target)
    bad_target["base_prediction_path"] = str(tmp_path / "other_prediction")
    with np.testing.assert_raises_regex(ValueError, "target-declared base_prediction_path"):
        validate_dev_target_relational_bindings(
            target=bad_target,
            prepare=prepare,
            context=context_metadata,
            fold_frame=frame,
            ground_truth_inputs=evidence,
            development_sample_ids=["dev"],
        )
    bad_fold_target = dict(target)
    bad_fold_target["fold_manifest_path"] = str(tmp_path / "other_folds.csv")
    with np.testing.assert_raises_regex(ValueError, "target-declared fold_manifest_path"):
        validate_dev_target_relational_bindings(
            target=bad_fold_target,
            prepare=prepare,
            context=context_metadata,
            fold_frame=frame,
            ground_truth_inputs=evidence,
            development_sample_ids=["dev"],
        )


def test_two_head_gate_preserves_low_uncertainty_source_and_can_drop_fp() -> None:
    result = apply_two_head_residual(
        source_label_index=np.asarray([0, 0, 2], dtype=np.uint8),
        base_posterior=np.asarray(
            [[0.8, 0.1, 0.1], [0.34, 0.33, 0.33], [0.1, 0.1, 0.8]], dtype=np.float32
        ),
        nuclei_entropy=np.asarray([0.2, 0.95, 0.95], dtype=np.float32),
        tissue_entropy=np.asarray([0.1, 0.1, 0.1], dtype=np.float32),
        model_class_probability=np.asarray(
            [[0.1, 0.8, 0.1], [0.1, 0.8, 0.1], [0.8, 0.1, 0.1]], dtype=np.float32
        ),
        keep_probability=np.asarray([0.9, 0.9, 0.1], dtype=np.float32),
        residual_lambda=0.75,
        nuclei_entropy_min=0.85,
        tissue_entropy_max=0.2,
        proposal_margin_min=0.1,
        keep_threshold=0.2,
    )

    assert result["keep_mask"].tolist() == [True, True, False]
    assert result["label_index"].tolist() == [0, 1, 2]
    assert result["relabel_count"] == 1
    assert result["drop_count"] == 1


def test_two_head_logistic_numeric_json_round_trip_is_deterministic() -> None:
    features = np.asarray(
        [
            [-2.0, 0.0],
            [-1.0, 0.2],
            [0.0, -1.0],
            [0.1, -0.8],
            [1.0, 0.8],
            [2.0, 1.0],
            [0.8, 2.0],
            [1.0, 2.2],
        ],
        dtype=np.float32,
    )
    keep = np.asarray([0, 0, 1, 1, 1, 1, 1, 1], dtype=np.uint8)
    classes = np.asarray([-1, -1, 0, 0, 1, 1, 2, 2], dtype=np.int8)
    first = fit_two_head_logistic(
        features,
        feature_names=["a", "b"],
        keep_target=keep,
        class_target=classes,
    )
    second = json.loads(json.dumps(first))
    keep_probability, class_probability = predict_two_head_logistic(
        first, features, feature_names=["a", "b"]
    )

    assert first == second
    assert first["optimizer_iterations"]["converged"] is True
    assert first["fixed_hyperparameters"]["tol"] == 0.0001
    assert first["fixed_hyperparameters"]["max_iter"] == 5000
    assert keep_probability.shape == (8,)
    assert class_probability.shape == (8, 3)
    np.testing.assert_allclose(class_probability.sum(axis=1), 1.0, atol=1e-6)


def test_cached_smoke_rejects_output_overlap_and_npz_substitution(tmp_path) -> None:
    context = tmp_path / "context"
    targets = tmp_path / "targets"
    context.mkdir()
    targets.mkdir()
    sample_ids = [f"sample-{index}" for index in range(4)]
    context_files = {}
    target_files = {}
    for sample_id in sample_ids:
        context_path = context / f"{sample_id}_nuclei_context_features.npz"
        target_path = targets / f"{sample_id}_targets.npz"
        np.savez_compressed(context_path, polygon_index=np.asarray([0], dtype=np.int32))
        np.savez_compressed(target_path, polygon_index=np.asarray([0], dtype=np.int32))
        context_files[sample_id] = {
            "path": str(context_path),
            "sha256": sha256_path(context_path),
            "rows": 1,
            "arrays": {},
        }
        target_files[sample_id] = {
            "path": str(target_path),
            "sha256": sha256_path(target_path),
            "rows": 1,
        }
    context_metadata = {
        "schema_version": "puma_nuclei_tissue_context_v1",
        "fold": 0,
        "track": 1,
        "files": context_files,
    }
    (context / "feature_metadata.json").write_text(
        json.dumps(context_metadata), encoding="utf-8"
    )
    target_metadata = {
        "schema_version": "puma_h2_development_targets_v1",
        "confirmation_ground_truth_opened": False,
        "model_input_allowed": False,
        "oof_context_manifest_allowed": False,
        "context_path": str(context),
        "context_sha256": sha256_path(context),
        "sample_ids": sample_ids,
        "files": target_files,
    }
    (targets / "target_metadata.json").write_text(
        json.dumps(target_metadata), encoding="utf-8"
    )
    validate_h2_cached_smoke_inputs(
        context_dir=context,
        targets_dir=targets,
        sample_ids=sample_ids,
        output_path=tmp_path / "smoke.json",
    )

    with np.testing.assert_raises_regex(ValueError, "overlaps"):
        validate_h2_cached_smoke_inputs(
            context_dir=context,
            targets_dir=targets,
            sample_ids=sample_ids,
            output_path=context / "smoke.json",
        )
    target_files[sample_ids[0]]["sha256"] = "0" * 64
    (targets / "target_metadata.json").write_text(
        json.dumps(target_metadata), encoding="utf-8"
    )
    with np.testing.assert_raises_regex(ValueError, "target NPZ"):
        validate_h2_cached_smoke_inputs(
            context_dir=context,
            targets_dir=targets,
            sample_ids=sample_ids,
            output_path=tmp_path / "smoke.json",
        )


def test_candidate_selection_enforces_micro_and_stable_tie_break() -> None:
    rows = [
        {"residual_lambda": 0.75, "nuclei_entropy_min": 0.0, "tissue_entropy_max": 1.0, "proposal_margin_min": 0.0, "keep_threshold": 0.0, "macro_f1": 0.50, "other_f1": 0.40, "mean_roi_micro_f1": 0.59},
        {"residual_lambda": 0.50, "nuclei_entropy_min": 0.0, "tissue_entropy_max": 1.0, "proposal_margin_min": 0.0, "keep_threshold": 0.0, "macro_f1": 0.49, "other_f1": 0.41, "mean_roi_micro_f1": 0.60},
        {"residual_lambda": 0.25, "nuclei_entropy_min": 0.0, "tissue_entropy_max": 1.0, "proposal_margin_min": 0.0, "keep_threshold": 0.0, "macro_f1": 0.49, "other_f1": 0.41, "mean_roi_micro_f1": 0.60},
    ]

    selected = select_gate_candidate(rows, base_mean_roi_micro_f1=0.60)

    assert selected["residual_lambda"] == 0.25


def test_development_gate_requires_full_context_to_beat_base_and_hard_prior() -> None:
    def report(macro: float, micro: float, other: float) -> dict[str, object]:
        return {
            "official_per_roi": {
                "macro_f1": macro,
                "mean_roi_micro_f1": micro,
                "f1_per_class": {
                    "nuclei_tumor": macro,
                    "nuclei_lymphocyte": macro,
                    "nuclei_other": other,
                },
            }
        }

    reports = {
        "BASE": report(0.400, 0.500, 0.300),
        "N_H": report(0.404, 0.501, 0.301),
        "N_U_M": report(0.407, 0.502, 0.302),
    }

    gate = _development_gate_from_reports(
        reports,
        ["nuclei_tumor", "nuclei_lymphocyte", "nuclei_other"],
    )

    assert gate["confirmation_allowed"] is True
    reports["N_U_M"] = report(0.405, 0.502, 0.302)
    assert (
        _development_gate_from_reports(
            reports,
            ["nuclei_tumor", "nuclei_lymphocyte", "nuclei_other"],
        )["confirmation_allowed"]
        is False
    )


def test_h2_gate_grid_has_preregistered_cardinality() -> None:
    shared = (
        len(H2_GATE_GRID["residual_lambda"])
        * len(H2_GATE_GRID["nuclei_entropy_min"])
        * len(H2_GATE_GRID["proposal_margin_min"])
        * len(H2_GATE_GRID["keep_threshold"])
    )

    assert shared == 54
    assert shared * len(H2_GATE_GRID["tissue_entropy_max"]) == 162
    assert (3 * shared) + (2 * shared * 3) == 486


def test_local_sweep_replay_matches_pinned_upstream_adapter() -> None:
    classes = ["nuclei_tumor", "nuclei_lymphocyte", "nuclei_other"]

    def polygon(label: str, x: float, score: float = 1.0) -> PolygonObject:
        return PolygonObject(
            label=label,
            points=[(x - 1.0, -1.0), (x + 1.0, -1.0), (x, 2.0)],
            score=score,
        )

    def payload(objects: list[PolygonObject]) -> dict[str, object]:
        return {
            "type": "Multiple polygons",
            "polygons": [
                {
                    "name": obj.label,
                    "score": obj.score,
                    "path_points": [[x, y, 0.0] for x, y in obj.points],
                }
                for obj in objects
            ],
        }

    ground_truth = {
        "a": [polygon(classes[0], 0.0), polygon(classes[2], 100.0)],
        "b": [polygon(classes[1], 50.0)],
    }
    predictions = {
        "a": [polygon(classes[0], 1.0), polygon(classes[1], 100.0)],
        "b": [polygon(classes[1], 65.0), polygon(classes[2], 50.0)],
    }
    ground_truth_features = {
        sample_id: _features(payload(objects), f"{sample_id}_gt.json")
        for sample_id, objects in ground_truth.items()
    }
    local = _recompute_h2_sweep_summary_local(
        sample_ids=["a", "b"],
        ground_truth_features=ground_truth_features,
        predictions=predictions,
    )
    coverage = load_exact_reference_coverage(Path(__file__).resolve().parents[1], 1)
    roi = [
        evaluate_nuclei_payload(
            track=1,
            sample_id=sample_id,
            ground_truth_payload=payload(ground_truth[sample_id]),
            prediction_payload=payload(predictions[sample_id]),
            exact_reference_coverage=coverage,
        )
        for sample_id in ("a", "b")
    ]
    official = aggregate_nuclei_report_results(roi, classes)

    assert local == {
        "macro_f1": official["official_per_roi"]["macro_f1"],
        "other_f1": official["official_per_roi"]["f1_per_class"]["nuclei_other"],
        "mean_roi_micro_f1": official["official_per_roi"]["mean_roi_micro_f1"],
        "aggregate_micro_f1": official["aggregate_counts"]["micro"]["f1"],
    }
    json.dumps(dict(coverage))


def test_h2_output_preflight_rejects_ancestor_and_descendant_overlap(tmp_path) -> None:
    context = tmp_path / "context"
    context.mkdir()
    with np.testing.assert_raises_regex(ValueError, "overlaps"):
        preflight_h2_output_paths(
            context / "prepare",
            tmp_path / "temporary",
            input_paths=[context],
        )
    with np.testing.assert_raises_regex(ValueError, "overlaps"):
        preflight_h2_output_paths(
            tmp_path,
            tmp_path / "temporary",
            input_paths=[context],
        )


def test_snapshot_directory_contract_accepts_real_content_addressed_layout(tmp_path) -> None:
    source = tmp_path / "source.py"
    source.write_text("VALUE = 1\n", encoding="utf-8")
    root = tmp_path / "snapshot"
    manifest, _ = snapshot_path_manifest({"source": source}, root)
    files = [entry["path"] for entry in manifest["entries"]]
    observed = {path.resolve() for path in root.rglob("*") if path.is_dir()}

    assert observed == expected_snapshot_directories(files, root)
