import csv
import json
import math
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pytest
import torch

from puma_research.provenance import canonical_sha256, sha256_path
import puma_research.provenance_v2 as provenance_v2
from puma_research.provenance_v2 import (
    LEDGER_V2_COLUMNS,
    LEDGER_V2_SCHEMA,
    ExperimentRecordV2,
    append_experiment_record_v2,
    build_path_manifest,
    capture_environment,
    hash_tensor_state,
    read_experiment_ledger_v2,
)
from puma_research.protocol_registry import get_evaluator_spec


EXPECTED_COLUMNS = [
    "schema_version",
    "record_id",
    "record_type",
    "run_id",
    "parent_run_id",
    "upstream_record_id",
    "status",
    "timestamp_utc",
    "task",
    "track",
    "model",
    "encoder",
    "initialization",
    "initialization_source_identity",
    "initialization_state_scope",
    "initialization_tensor_sha256",
    "initialization_source_path",
    "initialization_source_sha256",
    "seed",
    "fold",
    "split_id",
    "score_scope",
    "aggregation_method",
    "base_prediction_id",
    "evaluator_revision",
    "metric_schema_version",
    "config_path",
    "config_sha256",
    "effective_config_path",
    "effective_config_sha256",
    "effective_config_json",
    "checkpoint_path",
    "checkpoint_sha256",
    "predictions_path",
    "predictions_sha256",
    "run_summary_path",
    "run_summary_sha256",
    "protocol_report_path",
    "protocol_report_sha256",
    "gate_path",
    "gate_sha256",
    "code_fingerprint",
    "code_manifest_json",
    "workspace_fingerprint",
    "workspace_manifest_json",
    "environment_fingerprint",
    "environment_json",
    "determinism_status",
    "nondeterminism_warnings_json",
    "runtime_seconds",
    "peak_cuda_allocated_mb",
    "peak_cuda_reserved_mb",
    "gpu_name",
    "primary_metric",
    "primary_score",
    "per_class_metrics_json",
    "failure_reason",
]


def _valid_training(
    tmp_path: Path,
    record_id: str = "run-a:training",
    *,
    validation_sample_ids: tuple[str, ...] = ("sample-a",),
    foldless_manifest: bool = False,
) -> ExperimentRecordV2:
    tmp_path.mkdir(parents=True, exist_ok=True)
    run_id = record_id.split(":", 1)[0]
    config = tmp_path / "config.yaml"
    config.write_text("seed: 2026\n", encoding="utf-8")
    effective = tmp_path / "effective_config.json"
    effective_value = {"seed": 2026, "resolved_model": {"model_name": "test"}}
    effective.write_text(json.dumps(effective_value), encoding="utf-8")
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    best_checkpoint = tmp_path / "best_checkpoint.pt"
    best_checkpoint.write_bytes(b"best")
    tissue_manifest = tmp_path / "tissue_manifest.csv"
    if foldless_manifest:
        tissue_manifest.write_text(
            "sample_id\n"
            + "".join(f"{sample_id}\n" for sample_id in validation_sample_ids)
            + "training-sample\n",
            encoding="utf-8",
        )
        folds_manifest = tmp_path / "folds.csv"
        folds_manifest.write_text(
            "sample_id,fold\n"
            + "".join(f"{sample_id},0\n" for sample_id in validation_sample_ids)
            + "training-sample,1\n",
            encoding="utf-8",
        )
    else:
        tissue_manifest.write_text(
            "sample_id,fold\n"
            + "".join(f"{sample_id},0\n" for sample_id in validation_sample_ids)
            + "training-sample,1\n",
            encoding="utf-8",
        )
    summary = tmp_path / "run_summary.json"
    summary.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "status": "completed",
                "task": "tissue",
                "track": 1,
                "model_name": "test",
                "encoder_name": "test",
                "encoder_weights": "none",
                "seed": 2026,
                "fold": 0,
                "score_scope": "fair_cv",
                "aggregation_method": "tissue_micro",
                "config_sha256": canonical_sha256(effective_value),
                "artifacts": {
                    "checkpoint": {
                        "path": str(checkpoint.resolve()),
                        "sha256": sha256_path(checkpoint),
                    },
                    "best_checkpoint": {
                        "path": str(best_checkpoint.resolve()),
                        "sha256": sha256_path(best_checkpoint),
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    code_manifest, code_fingerprint = build_path_manifest({"trainer": config})
    workspace_paths = {
        "config": config,
        "effective_config": effective,
        "tissue_manifest": tissue_manifest,
    }
    if foldless_manifest:
        workspace_paths["folds"] = folds_manifest
    workspace_manifest, workspace_fingerprint = build_path_manifest(workspace_paths)
    environment, environment_fingerprint = capture_environment()
    return ExperimentRecordV2(
        schema_version=LEDGER_V2_SCHEMA,
        record_id=record_id,
        record_type="training",
        run_id=run_id,
        parent_run_id="",
        upstream_record_id="",
        status="completed",
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        task="tissue",
        track=1,
        model="test",
        encoder="test",
        initialization="random",
        initialization_source_identity="pytorch_seeded_random:2026",
        initialization_state_scope="encoder",
        initialization_tensor_sha256="a" * 64,
        initialization_source_path="",
        initialization_source_sha256="",
        seed=2026,
        fold=0,
        split_id="tissue_fold0",
        score_scope="fair_cv",
        aggregation_method="tissue_micro",
        base_prediction_id=run_id,
        evaluator_revision="",
        metric_schema_version="",
        config_path=str(config),
        config_sha256=sha256_path(config),
        effective_config_path=str(effective),
        effective_config_sha256=canonical_sha256(effective_value),
        effective_config=effective_value,
        checkpoint_path=str(checkpoint),
        checkpoint_sha256=sha256_path(checkpoint),
        predictions_path="",
        predictions_sha256="",
        run_summary_path=str(summary),
        run_summary_sha256=sha256_path(summary),
        protocol_report_path="",
        protocol_report_sha256="",
        gate_path="",
        gate_sha256="",
        code_fingerprint=code_fingerprint,
        code_manifest=code_manifest,
        workspace_fingerprint=workspace_fingerprint,
        workspace_manifest=workspace_manifest,
        environment_fingerprint=environment_fingerprint,
        environment=environment,
        determinism_status="best_effort",
        nondeterminism_warnings=["warn_only=True"],
        runtime_seconds=1.0,
        peak_cuda_allocated_mb=2.0,
        peak_cuda_reserved_mb=3.0,
        gpu_name="cpu",
        primary_metric="valid_mean_foreground_dice",
        primary_score=0.5,
        per_class_metrics={"tumor": 0.5},
        failure_reason="",
    )


def _valid_evaluation(tmp_path: Path, training: ExperimentRecordV2) -> ExperimentRecordV2:
    evaluator = get_evaluator_spec("tissue")
    checkpoint = tmp_path / "best_checkpoint.pt"
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    (predictions / "sample-a_tissue_mask.tif").write_bytes(b"mask")
    report = tmp_path / "report.json"
    report_payload = {
        "protocol_version": "puma_protocol_v1",
        "score_scope": "fair_cv",
        "split_id": "puma_seed2026_fold0",
        "base_prediction_id": "run-a",
        "fold": 0,
        "samples": 1,
        "metrics": {
            "aggregation_method": "tissue_micro",
            "average_micro_dice": 0.75,
            "per_class": {"tumor": {"dice": 0.75}},
        },
    }
    report.write_text(json.dumps(report_payload), encoding="utf-8")
    metadata = {
        "checkpoint_path": str(checkpoint.resolve()),
        "checkpoint_sha256": sha256_path(checkpoint),
        "checkpoint_run_id": training.run_id,
        "config_sha256": training.effective_config_sha256,
        "fold": 0,
        "runtime_seconds": 0.25,
        "peak_cuda_allocated_mb": 1.0,
        "peak_cuda_reserved_mb": 2.0,
        "gpu_name": "cpu",
        "predicted_sample_ids": ["sample-a"],
    }
    (predictions / "prediction_metadata.json").write_text(
        json.dumps(metadata), encoding="utf-8"
    )
    bound_report = tmp_path / "bound_report_v2.json"
    sample_ids = ["sample-a"]
    bound_report.write_text(
        json.dumps(
            {
                "schema_version": "puma_bound_protocol_report_v2",
                "protocol_version": report_payload["protocol_version"],
                "score_scope": report_payload["score_scope"],
                "split_id": report_payload["split_id"],
                "base_prediction_id": report_payload["base_prediction_id"],
                "fold": report_payload["fold"],
                "samples": len(sample_ids),
                "sample_ids": sample_ids,
                "sample_ids_sha256": canonical_sha256(
                    {
                        "schema_version": "puma_bound_protocol_sample_ids_v1",
                        "sample_ids": sample_ids,
                    }
                ),
                "original_report_path": str(report.resolve()),
                "original_report_sha256": sha256_path(report),
                "predictions_path": str(predictions.resolve()),
                "predictions_sha256": sha256_path(predictions),
                "evaluator_revision": evaluator.evaluator_revision,
                "metric_schema_version": evaluator.metric_schema_version,
                "metrics": report_payload["metrics"],
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return replace(
        training,
        record_id="run-a:evaluation:puma_protocol_v1",
        record_type="evaluation",
        upstream_record_id=training.record_id,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        split_id="puma_seed2026_fold0",
        base_prediction_id="run-a",
        evaluator_revision=evaluator.evaluator_revision,
        metric_schema_version=evaluator.metric_schema_version,
        checkpoint_path=str(checkpoint),
        checkpoint_sha256=sha256_path(checkpoint),
        predictions_path=str(predictions),
        predictions_sha256=sha256_path(predictions),
        protocol_report_path=str(bound_report),
        protocol_report_sha256=sha256_path(bound_report),
        runtime_seconds=0.25,
        peak_cuda_allocated_mb=1.0,
        peak_cuda_reserved_mb=2.0,
        primary_metric="average_micro_dice",
        primary_score=0.75,
        per_class_metrics={"tumor": 0.75},
    )


def test_v2_schema_is_exact_and_versioned() -> None:
    assert LEDGER_V2_SCHEMA == "puma_experiment_ledger_v2"
    assert LEDGER_V2_COLUMNS == EXPECTED_COLUMNS


def test_atomic_append_creates_backup_and_rejects_duplicate_record_id(tmp_path: Path) -> None:
    ledger = tmp_path / "experiments_v2.csv"
    first = _valid_training(tmp_path, "run-a:training")
    second = replace(first, record_id="run-b:training", run_id="run-b")
    append_experiment_record_v2(ledger, first)
    append_experiment_record_v2(ledger, second)
    backups = list((tmp_path / "backups").glob("experiments_v2_*.csv"))
    assert len(backups) == 1
    with backups[0].open(newline="", encoding="utf-8") as handle:
        assert [row["record_id"] for row in csv.DictReader(handle)] == [first.record_id]
    before = ledger.read_bytes()
    with pytest.raises(ValueError, match="duplicate record_id"):
        append_experiment_record_v2(ledger, first)
    assert ledger.read_bytes() == before


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("runtime_seconds", math.nan),
        ("peak_cuda_allocated_mb", math.inf),
        ("primary_score", -math.inf),
        ("per_class_metrics", {"tumor": math.nan}),
    ],
)
def test_non_finite_values_fail_closed(tmp_path: Path, field: str, value: object) -> None:
    record = replace(_valid_training(tmp_path), **{field: value})
    with pytest.raises(ValueError, match="finite"):
        append_experiment_record_v2(tmp_path / "ledger.csv", record)


def test_broken_evaluation_lineage_and_required_artifacts_fail_closed(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.csv"
    training = _valid_training(tmp_path)
    append_experiment_record_v2(ledger, training)
    evaluation = _valid_evaluation(tmp_path, training)
    with pytest.raises(ValueError, match="upstream"):
        append_experiment_record_v2(
            ledger, replace(evaluation, upstream_record_id="missing:training")
        )
    with pytest.raises(ValueError, match="predictions"):
        append_experiment_record_v2(
            ledger, replace(evaluation, predictions_path="", predictions_sha256="")
        )
    with pytest.raises(ValueError, match="hash"):
        append_experiment_record_v2(
            ledger, replace(evaluation, protocol_report_sha256="0" * 64)
        )


def test_evaluation_links_to_completed_training_and_round_trips(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.csv"
    training = _valid_training(tmp_path)
    evaluation = _valid_evaluation(tmp_path, training)
    append_experiment_record_v2(ledger, training)
    append_experiment_record_v2(ledger, evaluation)
    records = read_experiment_ledger_v2(ledger, verify_paths=True)
    assert [record.record_type for record in records] == ["training", "evaluation"]
    assert records[1].upstream_record_id == records[0].record_id
    assert records[1].run_id == records[0].run_id


def test_manifest_environment_and_tensor_hashes_are_repeatable(tmp_path: Path) -> None:
    path = tmp_path / "code.py"
    path.write_text("x = 1\n", encoding="utf-8")
    first_manifest, first_hash = build_path_manifest({"code.py": path})
    second_manifest, second_hash = build_path_manifest({"code.py": path})
    assert first_manifest == second_manifest
    assert first_hash == second_hash == canonical_sha256(first_manifest)
    environment, environment_hash = capture_environment()
    assert environment_hash == canonical_sha256(environment)
    assert {"python", "os", "pytorch", "cuda", "cudnn", "packages", "gpu"} <= set(
        environment
    )
    state = {"weight": torch.arange(6, dtype=torch.float32).reshape(2, 3)}
    assert hash_tensor_state(state) == hash_tensor_state(state)
    changed = {"weight": state["weight"].clone()}
    changed["weight"][0, 0] = 99
    assert hash_tensor_state(state) != hash_tensor_state(changed)


def test_existing_row_with_malformed_json_or_sha_is_rejected_before_append(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.csv"
    record = _valid_training(tmp_path)
    append_experiment_record_v2(ledger, record)
    with ledger.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows[0]["code_manifest_json"] = "not-json"
    with ledger.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LEDGER_V2_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    before = ledger.read_bytes()
    with pytest.raises(ValueError):
        append_experiment_record_v2(
            ledger, replace(record, record_id="run-b:training", run_id="run-b")
        )
    assert ledger.read_bytes() == before


def test_immutable_snapshot_survives_live_source_edits_and_allows_append(
    tmp_path: Path,
) -> None:
    snapshot_path_manifest = getattr(provenance_v2, "snapshot_path_manifest")
    live_code = tmp_path / "live" / "trainer.py"
    live_code.parent.mkdir()
    live_code.write_text("VERSION = 1\n", encoding="utf-8")
    live_config = tmp_path / "live" / "config.yaml"
    live_config.write_text("seed: 2026\n", encoding="utf-8")
    code_manifest, code_fingerprint = snapshot_path_manifest(
        {"trainer": live_code}, tmp_path / "snapshot" / "code"
    )
    workspace_manifest, workspace_fingerprint = snapshot_path_manifest(
        {"config": live_config}, tmp_path / "snapshot" / "workspace"
    )
    snapshot_config = Path(workspace_manifest["entries"][0]["path"])
    record = replace(
        _valid_training(tmp_path / "record"),
        config_path=str(snapshot_config),
        config_sha256=sha256_path(snapshot_config),
        code_manifest=code_manifest,
        code_fingerprint=code_fingerprint,
        workspace_manifest=workspace_manifest,
        workspace_fingerprint=workspace_fingerprint,
    )
    ledger = tmp_path / "ledger.csv"
    append_experiment_record_v2(ledger, record)

    live_code.write_text("VERSION = 2\n", encoding="utf-8")
    live_config.write_text("seed: 9999\n", encoding="utf-8")
    append_experiment_record_v2(
        ledger, replace(record, record_id="run-b:training", run_id="run-b")
    )

    records = read_experiment_ledger_v2(ledger, verify_paths=True)
    assert [item.record_id for item in records] == [
        "run-a:training",
        "run-b:training",
    ]
    assert all(
        Path(entry["path"]).is_relative_to(tmp_path / "snapshot")
        for item in records
        for manifest in (item.code_manifest, item.workspace_manifest)
        for entry in manifest["entries"]
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("task", "other-task"),
        ("track", 2),
        ("model", "other-model"),
        ("encoder", "other-encoder"),
        ("initialization", "imagenet"),
        ("initialization_source_identity", "other-source"),
        ("initialization_tensor_sha256", "b" * 64),
        ("seed", 7),
        ("fold", 1),
        ("score_scope", "proxy"),
    ],
)
def test_evaluation_rejects_mismatched_upstream_identity(
    tmp_path: Path, field: str, value: object
) -> None:
    ledger = tmp_path / "ledger.csv"
    training = _valid_training(tmp_path)
    append_experiment_record_v2(ledger, training)
    evaluation = replace(_valid_evaluation(tmp_path, training), **{field: value})
    with pytest.raises(ValueError, match="upstream .*identity|upstream config"):
        append_experiment_record_v2(ledger, evaluation)


def test_evaluation_rejects_mismatched_upstream_config_identity(
    tmp_path: Path,
) -> None:
    ledger = tmp_path / "ledger.csv"
    training = _valid_training(tmp_path)
    append_experiment_record_v2(ledger, training)
    evaluation = _valid_evaluation(tmp_path, training)
    other_config = tmp_path / "other-config.yaml"
    other_config.write_text("seed: 7\n", encoding="utf-8")
    evaluation = replace(
        evaluation,
        config_path=str(other_config),
        config_sha256=sha256_path(other_config),
    )
    with pytest.raises(ValueError, match="upstream config identity"):
        append_experiment_record_v2(ledger, evaluation)


def test_evaluation_rejects_checkpoint_not_recorded_by_upstream_summary(
    tmp_path: Path,
) -> None:
    ledger = tmp_path / "ledger.csv"
    training = _valid_training(tmp_path)
    append_experiment_record_v2(ledger, training)
    evaluation = _valid_evaluation(tmp_path, training)
    unrelated = tmp_path / "unrelated.pt"
    unrelated.write_bytes(b"unrelated")
    metadata_path = Path(evaluation.predictions_path) / "prediction_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["checkpoint_path"] = str(unrelated.resolve())
    metadata["checkpoint_sha256"] = sha256_path(unrelated)
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    evaluation = replace(
        evaluation,
        checkpoint_path=str(unrelated),
        checkpoint_sha256=sha256_path(unrelated),
        predictions_sha256=sha256_path(evaluation.predictions_path),
    )
    with pytest.raises(ValueError, match="upstream checkpoint"):
        append_experiment_record_v2(ledger, evaluation)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("evaluator_revision", "unsupported-evaluator"),
        ("metric_schema_version", "unsupported-schema"),
    ],
)
def test_evaluation_rejects_unsupported_protocol_identity(
    tmp_path: Path, field: str, value: str
) -> None:
    ledger = tmp_path / "ledger.csv"
    training = _valid_training(tmp_path)
    append_experiment_record_v2(ledger, training)
    with pytest.raises(ValueError, match="supported .*identity"):
        append_experiment_record_v2(
            ledger, replace(_valid_evaluation(tmp_path, training), **{field: value})
        )


@pytest.mark.parametrize(
    "mismatch",
    ["missing_output", "extra_output", "metadata_ids", "report_count", "expected_set"],
)
def test_evaluation_rejects_incomplete_or_mismatched_prediction_samples(
    tmp_path: Path, mismatch: str
) -> None:
    expected_ids = ("sample-a", "sample-b") if mismatch == "expected_set" else ("sample-a",)
    training = _valid_training(tmp_path, validation_sample_ids=expected_ids)
    evaluation = _valid_evaluation(tmp_path, training)
    predictions = Path(evaluation.predictions_path)
    report = Path(evaluation.protocol_report_path)
    metadata_path = predictions / "prediction_metadata.json"
    if mismatch == "missing_output":
        (predictions / "sample-a_tissue_mask.tif").unlink()
    elif mismatch == "extra_output":
        (predictions / "sample-b_tissue_mask.tif").write_bytes(b"mask")
    elif mismatch == "metadata_ids":
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["predicted_sample_ids"] = ["sample-b"]
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    elif mismatch == "report_count":
        payload = json.loads(report.read_text(encoding="utf-8"))
        payload["samples"] = 2
        report.write_text(json.dumps(payload), encoding="utf-8")
    evaluation = replace(
        evaluation,
        predictions_sha256=sha256_path(predictions),
        protocol_report_sha256=sha256_path(report),
    )
    ledger = tmp_path / "ledger.csv"
    append_experiment_record_v2(ledger, training)
    with pytest.raises(ValueError, match="prediction .*sample|report sample"):
        append_experiment_record_v2(ledger, evaluation)


@pytest.mark.parametrize(
    "mismatch",
    [
        "missing_ids",
        "duplicate_ids",
        "same_count_different_ids",
        "bad_sample_hash",
        "wrong_original_report_path",
        "wrong_original_report_hash",
        "wrong_predictions_path",
        "wrong_predictions_hash",
        "wrong_evaluator",
        "wrong_metric_schema",
        "wrong_metrics",
        "metadata_ids",
        "output_ids",
        "expected_fold_ids",
    ],
)
def test_bound_protocol_report_rejects_every_identity_mismatch(
    tmp_path: Path, mismatch: str
) -> None:
    expected_ids = ("sample-b",) if mismatch == "expected_fold_ids" else ("sample-a",)
    training = _valid_training(tmp_path, validation_sample_ids=expected_ids)
    evaluation = _valid_evaluation(tmp_path, training)
    bound_path = Path(evaluation.protocol_report_path)
    bound = json.loads(bound_path.read_text(encoding="utf-8"))
    predictions = Path(evaluation.predictions_path)
    metadata_path = predictions / "prediction_metadata.json"

    if mismatch == "missing_ids":
        bound["sample_ids"] = []
    elif mismatch == "duplicate_ids":
        bound["sample_ids"] = ["sample-a", "sample-a"]
    elif mismatch == "same_count_different_ids":
        bound["sample_ids"] = ["sample-b"]
    elif mismatch == "bad_sample_hash":
        bound["sample_ids_sha256"] = "0" * 64
    elif mismatch == "wrong_original_report_path":
        bound["original_report_path"] = str(tmp_path / "missing-report.json")
    elif mismatch == "wrong_original_report_hash":
        bound["original_report_sha256"] = "0" * 64
    elif mismatch == "wrong_predictions_path":
        bound["predictions_path"] = str(tmp_path / "other-predictions")
    elif mismatch == "wrong_predictions_hash":
        bound["predictions_sha256"] = "0" * 64
    elif mismatch == "wrong_evaluator":
        bound["evaluator_revision"] = "wrong-evaluator"
    elif mismatch == "wrong_metric_schema":
        bound["metric_schema_version"] = "wrong-schema"
    elif mismatch == "wrong_metrics":
        bound["metrics"]["average_micro_dice"] = 0.5
    elif mismatch == "metadata_ids":
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["predicted_sample_ids"] = ["sample-b"]
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        bound["predictions_sha256"] = sha256_path(predictions)
        evaluation = replace(evaluation, predictions_sha256=sha256_path(predictions))
    elif mismatch == "output_ids":
        (predictions / "sample-a_tissue_mask.tif").rename(
            predictions / "sample-b_tissue_mask.tif"
        )
        bound["predictions_sha256"] = sha256_path(predictions)
        evaluation = replace(evaluation, predictions_sha256=sha256_path(predictions))

    bound_path.write_text(json.dumps(bound, sort_keys=True), encoding="utf-8")
    evaluation = replace(
        evaluation, protocol_report_sha256=sha256_path(bound_path)
    )
    ledger = tmp_path / "ledger.csv"
    append_experiment_record_v2(ledger, training)
    with pytest.raises(
        ValueError,
        match="bound protocol report|sample identity|prediction .*sample|protocol report",
    ):
        append_experiment_record_v2(ledger, evaluation)


@pytest.mark.parametrize(
    "mismatch",
    ["parent", "workspace", "run_summary", "split", "base_prediction"],
)
def test_evaluation_rejects_unbound_inherited_or_derived_identity(
    tmp_path: Path, mismatch: str
) -> None:
    ledger = tmp_path / "ledger.csv"
    training = _valid_training(tmp_path)
    append_experiment_record_v2(ledger, training)
    evaluation = _valid_evaluation(tmp_path, training)
    if mismatch == "parent":
        evaluation = replace(evaluation, parent_run_id="other-parent")
    elif mismatch == "workspace":
        other = tmp_path / "other-workspace.txt"
        other.write_text("other", encoding="utf-8")
        manifest, fingerprint = build_path_manifest({"other": other})
        evaluation = replace(
            evaluation,
            workspace_manifest=manifest,
            workspace_fingerprint=fingerprint,
        )
    elif mismatch == "run_summary":
        other = tmp_path / "other-summary.json"
        other.write_text(
            Path(training.run_summary_path).read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        evaluation = replace(
            evaluation,
            run_summary_path=str(other),
            run_summary_sha256=sha256_path(other),
        )
    else:
        report = Path(evaluation.protocol_report_path)
        payload = json.loads(report.read_text(encoding="utf-8"))
        if mismatch == "split":
            payload["split_id"] = "attacker_controlled_split"
            evaluation = replace(evaluation, split_id=payload["split_id"])
        else:
            payload["base_prediction_id"] = "attacker-controlled-prediction"
            evaluation = replace(
                evaluation, base_prediction_id=payload["base_prediction_id"]
            )
        report.write_text(json.dumps(payload), encoding="utf-8")
        evaluation = replace(
            evaluation, protocol_report_sha256=sha256_path(report)
        )
    with pytest.raises(
        ValueError,
        match="upstream (parent|workspace|run_summary)|supported split identity|upstream prediction identity",
    ):
        append_experiment_record_v2(ledger, evaluation)


def _replace_workspace_split_sources(
    training: ExperimentRecordV2,
    tmp_path: Path,
    *,
    tissue_csv: str,
    folds_csv: str,
) -> ExperimentRecordV2:
    tissue = tmp_path / "foldless_tissue.csv"
    folds = tmp_path / "folds.csv"
    tissue.write_text(tissue_csv, encoding="utf-8")
    folds.write_text(folds_csv, encoding="utf-8")
    manifest, fingerprint = build_path_manifest(
        {"folds": folds, "tissue_manifest": tissue}
    )
    return replace(
        training,
        workspace_manifest=manifest,
        workspace_fingerprint=fingerprint,
    )


def test_foldless_tissue_manifest_joins_snapshotted_folds(tmp_path: Path) -> None:
    training = _valid_training(tmp_path, foldless_manifest=True)
    evaluation = _valid_evaluation(tmp_path, training)
    ledger = tmp_path / "ledger.csv"
    append_experiment_record_v2(ledger, training)
    append_experiment_record_v2(ledger, evaluation)
    assert len(read_experiment_ledger_v2(ledger, verify_paths=True)) == 2


@pytest.mark.parametrize(
    ("case", "tissue_csv", "folds_csv", "message"),
    [
        (
            "duplicate_tissue",
            "sample_id\nsample-a\nsample-a\n",
            "sample_id,fold\nsample-a,0\n",
            "duplicate tissue manifest sample_id",
        ),
        (
            "missing_mapping",
            "sample_id\nsample-a\nsample-b\n",
            "sample_id,fold\nsample-a,0\n",
            "missing fold assignments",
        ),
        (
            "conflicting_mapping",
            "sample_id\nsample-a\n",
            "sample_id,fold\nsample-a,0\nsample-a,1\n",
            "conflicting fold assignments",
        ),
        (
            "duplicate_mapping",
            "sample_id\nsample-a\n",
            "sample_id,fold\nsample-a,0\nsample-a,0\n",
            "duplicate fold assignments",
        ),
        (
            "malformed_mapping",
            "sample_id\nsample-a\n",
            "sample_id,fold\nsample-a,not-a-fold\n",
            "malformed fold value",
        ),
        (
            "extra_mapping",
            "sample_id\nsample-a\n",
            "sample_id,fold\nsample-a,0\nghost,1\n",
            "extra fold assignments",
        ),
    ],
)
def test_foldless_manifest_mapping_errors_fail_closed(
    tmp_path: Path,
    case: str,
    tissue_csv: str,
    folds_csv: str,
    message: str,
) -> None:
    training = _replace_workspace_split_sources(
        _valid_training(tmp_path / "base"),
        tmp_path,
        tissue_csv=tissue_csv,
        folds_csv=folds_csv,
    )
    evaluation = _valid_evaluation(tmp_path / "base", training)
    ledger = tmp_path / "ledger.csv"
    append_experiment_record_v2(ledger, training)
    with pytest.raises(ValueError, match=message):
        append_experiment_record_v2(ledger, evaluation)
