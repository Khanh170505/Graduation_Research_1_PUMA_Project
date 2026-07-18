from __future__ import annotations

from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from scripts.build_verified_oof_manifest import build_manifest_from_spec

from puma_research.oof_producer import (
    VERIFIED_OOF_SCHEMA,
    VerifiedOOFRecord,
    audit_verified_oof_records,
    build_verified_oof_records,
)
from puma_research.provenance import canonical_sha256, sha256_path
from puma_research.provenance_v2 import (
    append_experiment_record_v2,
    build_path_manifest,
)
from puma_research.protocol_registry import get_evaluator_spec, get_oof_producer_spec
from test_provenance_v2 import _valid_training


def _producer(tmp_path: Path, *, opaque_checkpoint: bool = False):
    training = _valid_training(tmp_path)
    effective = {
        "seed": 2026,
        "cli": {"fold": 0},
        "resolved_model": {"model_name": "test"},
    }
    effective_path = Path(training.effective_config_path)
    effective_path.write_text(json.dumps(effective), encoding="utf-8")
    config_hash = canonical_sha256(effective)
    checkpoint = Path(training.checkpoint_path)
    spec = get_oof_producer_spec("tissue")
    if opaque_checkpoint:
        checkpoint.write_bytes(b"opaque checkpoint bytes")
    else:
        torch.save(
            {
                "producer_schema_version": spec.producer_schema_version,
                "effective_config": effective,
                "config_sha256": config_hash,
                "protocol_version": "puma_protocol_v1",
                "heldout_fold": 0,
                "split_id": "puma_seed2026_fold0",
                "model_state": {"weight": torch.zeros(1)},
            },
            checkpoint,
        )
    summary_path = Path(training.run_summary_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["config_sha256"] = config_hash
    summary["artifacts"]["checkpoint"] = {
        "path": str(checkpoint.resolve()),
        "sha256": sha256_path(checkpoint),
    }
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    entries = {
        entry["logical_path"]: Path(entry["path"])
        for entry in training.workspace_manifest["entries"]
    }
    workspace_manifest, workspace_fingerprint = build_path_manifest(entries)
    training = replace(
        training,
        effective_config=effective,
        effective_config_sha256=config_hash,
        checkpoint_path=str(checkpoint),
        checkpoint_sha256=sha256_path(checkpoint),
        run_summary_sha256=sha256_path(summary_path),
        workspace_manifest=workspace_manifest,
        workspace_fingerprint=workspace_fingerprint,
    )
    ledger = tmp_path / "ledger.csv"
    append_experiment_record_v2(ledger, training)
    return training, ledger


def _record(tmp_path: Path, *, opaque_checkpoint: bool = False) -> VerifiedOOFRecord:
    training, ledger = _producer(tmp_path, opaque_checkpoint=opaque_checkpoint)
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    Image.fromarray(np.asarray([[0, 1], [2, 5]], dtype=np.uint8)).save(
        predictions / "sample-a_tissue_mask.tif"
    )
    metadata = {
        "task": "tissue",
        "track": 1,
        "class_order": list(get_evaluator_spec("tissue").class_order),
        "prediction_schema_version": "puma_tissue_prediction_v1",
        "content_type": "tissue_mask_directory",
        "checkpoint_path": str(Path(training.checkpoint_path).resolve()),
        "checkpoint_sha256": training.checkpoint_sha256,
        "checkpoint_run_id": training.run_id,
        "config_sha256": training.effective_config_sha256,
        "fold": 0,
        "split_id": "puma_seed2026_fold0",
        "training_folds": [1, 2, 3, 4],
        "producer_record_id": training.record_id,
        "predicted_sample_ids": ["sample-a"],
        "runtime_seconds": 0.1,
        "peak_cuda_allocated_mb": 0.0,
        "peak_cuda_reserved_mb": 0.0,
        "gpu_name": "cpu",
    }
    metadata_path = predictions / "prediction_metadata.json"
    metadata_path.write_text(json.dumps(metadata, sort_keys=True), encoding="utf-8")
    fold_entry = next(
        entry
        for entry in training.workspace_manifest["entries"]
        if entry["logical_path"] == "tissue_manifest"
    )
    expected_ids = ["sample-a"]
    return VerifiedOOFRecord(
        schema_version=VERIFIED_OOF_SCHEMA,
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        sample_id="sample-a",
        source_kind="model_prediction",
        consumer_task="nuclei_refiner",
        producer_ledger_path=str(ledger.resolve()),
        producer_ledger_sha256=sha256_path(ledger),
        producer_record_id=training.record_id,
        producer_row_sha256=canonical_sha256(training.to_row()),
        producer_task="tissue",
        producer_track=training.track,
        producer_model=training.model,
        producer_run_id=training.run_id,
        producer_schema_version="puma_tissue_checkpoint_v2",
        prediction_schema_version="puma_tissue_prediction_v1",
        prediction_content_type="tissue_mask_directory",
        checkpoint_path=training.checkpoint_path,
        checkpoint_sha256=training.checkpoint_sha256,
        prediction_path=str(predictions.resolve()),
        prediction_sha256=sha256_path(predictions),
        prediction_metadata_path=str(metadata_path.resolve()),
        prediction_metadata_sha256=sha256_path(metadata_path),
        fold_manifest_path=str(fold_entry["path"]),
        fold_manifest_sha256=str(fold_entry["sha256"]),
        heldout_fold=0,
        split_id="puma_seed2026_fold0",
        training_folds=[1, 2, 3, 4],
        expected_sample_ids=expected_ids,
        expected_sample_ids_sha256=canonical_sha256(
            {"schema_version": "puma_bound_protocol_sample_ids_v1", "sample_ids": expected_ids}
        ),
    )


def test_completed_tissue_producer_checkpoint_config_and_directory_pass(tmp_path: Path) -> None:
    record = _record(tmp_path)
    report = audit_verified_oof_records(
        [record],
        authoritative_sample_folds={"sample-a": 0},
        allowed_prediction_roots=[tmp_path / "predictions"],
        forbidden_source_paths=[],
    )
    assert not report.passed and not report.certified
    assert any("fold coverage" in error for error in report.errors)


def test_oof_audit_reuses_identical_fold_root_validation(
    tmp_path: Path, monkeypatch
) -> None:
    import puma_research.oof_producer as module

    record = _record(tmp_path)
    calls = 0

    def fake_validate(*args, **kwargs):
        nonlocal calls
        calls += 1
        return 0

    monkeypatch.setattr(module, "_validate_one", fake_validate)
    module.audit_verified_oof_records(
        [record, replace(record, created_at_utc="later")],
        authoritative_sample_folds={"sample-a": 0},
        allowed_prediction_roots=[tmp_path],
        forbidden_source_paths=[],
    )

    assert calls == 1


def test_verified_oof_records_are_materialized_from_bound_producer(
    tmp_path: Path,
) -> None:
    source = _record(tmp_path)

    records = build_verified_oof_records(
        producer_ledger_path=source.producer_ledger_path,
        producer_record_id=source.producer_record_id,
        checkpoint_path=source.checkpoint_path,
        prediction_path=source.prediction_path,
        consumer_task="nuclei_refiner",
    )

    assert len(records) == 1
    assert records[0].sample_id == "sample-a"
    assert records[0].producer_row_sha256 == source.producer_row_sha256
    assert records[0].prediction_sha256 == source.prediction_sha256

    payload = build_manifest_from_spec(
        {
            "producer_ledger_path": source.producer_ledger_path,
            "consumer_task": "nuclei_refiner",
            "producers": [
                {
                    "producer_record_id": source.producer_record_id,
                    "checkpoint_path": source.checkpoint_path,
                    "prediction_path": source.prediction_path,
                }
            ],
        }
    )
    assert [item["sample_id"] for item in payload] == ["sample-a"]


def test_declared_best_checkpoint_is_valid_oof_producer_artifact(tmp_path: Path) -> None:
    record = _record(tmp_path)
    ledger_path = Path(record.producer_ledger_path)
    ledger_path.unlink()
    training, _ = _producer(tmp_path / "best-producer")
    final_checkpoint = Path(training.checkpoint_path)
    best_checkpoint = final_checkpoint.with_name("best_checkpoint.pt")
    best_checkpoint.write_bytes(final_checkpoint.read_bytes())
    summary_path = Path(training.run_summary_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["artifacts"]["best_checkpoint"] = {
        "path": str(best_checkpoint.resolve()),
        "sha256": sha256_path(best_checkpoint),
    }
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    training = replace(training, run_summary_sha256=sha256_path(summary_path))
    ledger = tmp_path / "best-ledger.csv"
    append_experiment_record_v2(ledger, training)
    fold_entry = next(
        entry
        for entry in training.workspace_manifest["entries"]
        if entry["logical_path"] == "tissue_manifest"
    )

    predictions = Path(record.prediction_path)
    metadata_path = predictions / "prediction_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata.update(
        {
            "checkpoint_path": str(best_checkpoint.resolve()),
            "checkpoint_sha256": sha256_path(best_checkpoint),
            "checkpoint_run_id": training.run_id,
            "config_sha256": training.effective_config_sha256,
            "producer_record_id": training.record_id,
        }
    )
    metadata_path.write_text(json.dumps(metadata, sort_keys=True), encoding="utf-8")
    candidate = replace(
        record,
        producer_ledger_path=str(ledger.resolve()),
        producer_ledger_sha256=sha256_path(ledger),
        producer_record_id=training.record_id,
        producer_row_sha256=canonical_sha256(training.to_row()),
        producer_run_id=training.run_id,
        checkpoint_path=str(best_checkpoint.resolve()),
        checkpoint_sha256=sha256_path(best_checkpoint),
        prediction_sha256=sha256_path(predictions),
        prediction_metadata_sha256=sha256_path(metadata_path),
        fold_manifest_path=str(fold_entry["path"]),
        fold_manifest_sha256=str(fold_entry["sha256"]),
    )

    report = audit_verified_oof_records(
        [candidate],
        authoritative_sample_folds={"sample-a": 0},
        allowed_prediction_roots=[predictions],
        forbidden_source_paths=[],
    )

    assert not report.certified
    assert report.errors == [
        "verified OOF fold coverage mismatch: expected [0, 1, 2, 3, 4], covered [0]"
    ]


def test_opaque_checkpoint_colluding_folds_and_arbitrary_bin_are_rejected(tmp_path: Path) -> None:
    record = _record(tmp_path, opaque_checkpoint=True)
    arbitrary = tmp_path / "predictions.bin"
    arbitrary.write_bytes(b"arbitrary")
    colluding = replace(
        record,
        heldout_fold=4,
        split_id="puma_seed2026_fold4",
        training_folds=[0, 1, 2, 3],
        prediction_path=str(arbitrary),
        prediction_sha256=sha256_path(arbitrary),
    )
    report = audit_verified_oof_records(
        [colluding],
        authoritative_sample_folds={"sample-a": 4},
        allowed_prediction_roots=[tmp_path],
        forbidden_source_paths=[],
    )
    assert not report.passed and not report.certified
    assert any("checkpoint" in error for error in report.errors)


def test_diagnostic_ground_truth_or_extra_report_content_is_rejected(tmp_path: Path) -> None:
    record = _record(tmp_path)
    prediction = Path(record.prediction_path)
    (prediction / "diagnostic_error_by_tissue.json").write_text(
        json.dumps({"evaluation_only": True}), encoding="utf-8"
    )
    leaked = replace(record, prediction_sha256=sha256_path(prediction))
    report = audit_verified_oof_records(
        [leaked],
        authoritative_sample_folds={"sample-a": 0},
        allowed_prediction_roots=[prediction],
        forbidden_source_paths=[],
    )
    assert not report.passed
    assert any("extra or missing" in error for error in report.errors)


def test_legacy_nuclei_producer_schema_fails_closed(tmp_path: Path) -> None:
    record = replace(
        _record(tmp_path),
        producer_task="nuclei",
        producer_schema_version="puma_nuclei_checkpoint_unregistered",
        prediction_schema_version="puma_nuclei_prediction_v1",
        prediction_content_type="nuclei_multiple_polygons_directory",
    )
    report = audit_verified_oof_records(
        [record],
        authoritative_sample_folds={"sample-a": 0},
        allowed_prediction_roots=[tmp_path],
        forbidden_source_paths=[],
    )
    assert not report.passed
    assert any("schema/content identity mismatch" in error for error in report.errors)


def _full_five_fold_records(
    tmp_path: Path,
) -> tuple[list[VerifiedOOFRecord], dict[str, int], Path]:
    sample_folds = {f"sample-{fold}": fold for fold in range(5)}
    shared_manifest = tmp_path / "authoritative-folds.csv"
    shared_manifest.write_text(
        "sample_id,fold\n"
        + "".join(f"{sample_id},{fold}\n" for sample_id, fold in sample_folds.items()),
        encoding="utf-8",
    )
    spec = get_oof_producer_spec("tissue")
    trainings = []
    for fold in range(5):
        fold_root = tmp_path / f"fold-{fold}"
        training = _valid_training(fold_root, record_id=f"run-{fold}:training")
        effective = {
            "seed": 2026,
            "cli": {"fold": fold},
            "resolved_model": {"model_name": "test"},
        }
        effective_path = Path(training.effective_config_path)
        effective_path.write_text(json.dumps(effective), encoding="utf-8")
        config_hash = canonical_sha256(effective)
        checkpoint = Path(training.checkpoint_path)
        torch.save(
            {
                "producer_schema_version": spec.producer_schema_version,
                "effective_config": effective,
                "config_sha256": config_hash,
                "protocol_version": "puma_protocol_v1",
                "heldout_fold": fold,
                "split_id": f"puma_seed2026_fold{fold}",
                "model_state": {"weight": torch.zeros(1)},
            },
            checkpoint,
        )
        summary_path = Path(training.run_summary_path)
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["fold"] = fold
        summary["config_sha256"] = config_hash
        summary["artifacts"]["checkpoint"] = {
            "path": str(checkpoint.resolve()),
            "sha256": sha256_path(checkpoint),
        }
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
        workspace_manifest, workspace_fingerprint = build_path_manifest(
            {
                "config": Path(training.config_path),
                "effective_config": effective_path,
                "tissue_manifest": shared_manifest,
            }
        )
        trainings.append(
            replace(
                training,
                fold=fold,
                split_id=f"tissue_fold{fold}",
                effective_config=effective,
                effective_config_sha256=config_hash,
                checkpoint_sha256=sha256_path(checkpoint),
                run_summary_sha256=sha256_path(summary_path),
                workspace_manifest=workspace_manifest,
                workspace_fingerprint=workspace_fingerprint,
            )
        )

    ledger = tmp_path / "five-fold-ledger.csv"
    for training in trainings:
        append_experiment_record_v2(ledger, training)

    prediction_root = tmp_path / "five-fold-predictions"
    prediction_root.mkdir()
    records: list[VerifiedOOFRecord] = []
    for fold, training in enumerate(trainings):
        sample_id = f"sample-{fold}"
        predictions = prediction_root / f"fold-{fold}"
        predictions.mkdir()
        Image.fromarray(np.asarray([[0, 1], [2, 5]], dtype=np.uint8)).save(
            predictions / f"{sample_id}_tissue_mask.tif"
        )
        metadata = {
            "task": "tissue",
            "track": 1,
            "class_order": list(get_oof_producer_spec("tissue").registered_folds),
            "prediction_schema_version": "puma_tissue_prediction_v1",
            "content_type": "tissue_mask_directory",
            "checkpoint_path": str(Path(training.checkpoint_path).resolve()),
            "checkpoint_sha256": training.checkpoint_sha256,
            "checkpoint_run_id": training.run_id,
            "config_sha256": training.effective_config_sha256,
            "fold": fold,
            "split_id": f"puma_seed2026_fold{fold}",
            "training_folds": sorted(set(range(5)) - {fold}),
            "producer_record_id": training.record_id,
            "predicted_sample_ids": [sample_id],
            "runtime_seconds": 0.1,
            "peak_cuda_allocated_mb": 0.0,
            "peak_cuda_reserved_mb": 0.0,
            "gpu_name": "cpu",
        }
        metadata["class_order"] = list(get_evaluator_spec("tissue").class_order)
        metadata_path = predictions / "prediction_metadata.json"
        metadata_path.write_text(json.dumps(metadata, sort_keys=True), encoding="utf-8")
        fold_entry = next(
            entry
            for entry in training.workspace_manifest["entries"]
            if entry["logical_path"] == "tissue_manifest"
        )
        expected_ids = [sample_id]
        records.append(
            VerifiedOOFRecord(
                schema_version=VERIFIED_OOF_SCHEMA,
                created_at_utc=datetime.now(timezone.utc).isoformat(),
                sample_id=sample_id,
                source_kind="model_prediction",
                consumer_task="nuclei_refiner",
                producer_ledger_path=str(ledger.resolve()),
                producer_ledger_sha256=sha256_path(ledger),
                producer_record_id=training.record_id,
                producer_row_sha256=canonical_sha256(training.to_row()),
                producer_task="tissue",
                producer_track=training.track,
                producer_model=training.model,
                producer_run_id=training.run_id,
                producer_schema_version=spec.producer_schema_version,
                prediction_schema_version=spec.prediction_schema_version,
                prediction_content_type=spec.prediction_content_type,
                checkpoint_path=training.checkpoint_path,
                checkpoint_sha256=training.checkpoint_sha256,
                prediction_path=str(predictions.resolve()),
                prediction_sha256=sha256_path(predictions),
                prediction_metadata_path=str(metadata_path.resolve()),
                prediction_metadata_sha256=sha256_path(metadata_path),
                fold_manifest_path=str(fold_entry["path"]),
                fold_manifest_sha256=str(fold_entry["sha256"]),
                heldout_fold=fold,
                split_id=f"puma_seed2026_fold{fold}",
                training_folds=sorted(set(range(5)) - {fold}),
                expected_sample_ids=expected_ids,
                expected_sample_ids_sha256=canonical_sha256(
                    {
                        "schema_version": "puma_bound_protocol_sample_ids_v1",
                        "sample_ids": expected_ids,
                    }
                ),
            )
        )
    return records, sample_folds, prediction_root


def test_full_authoritative_five_fold_oof_coverage_passes(tmp_path: Path) -> None:
    records, sample_folds, prediction_root = _full_five_fold_records(tmp_path)
    report = audit_verified_oof_records(
        records,
        authoritative_sample_folds=sample_folds,
        allowed_prediction_roots=[prediction_root],
        forbidden_source_paths=[],
    )
    assert report.passed and report.certified
    assert report.authoritative_fold_matches == 5
    assert report.covered_folds == [0, 1, 2, 3, 4]


def test_partial_one_record_and_missing_coverage_are_rejected(tmp_path: Path) -> None:
    records, sample_folds, prediction_root = _full_five_fold_records(tmp_path)
    for partial in (records[:1], records[:-1]):
        report = audit_verified_oof_records(
            partial,
            authoritative_sample_folds=sample_folds,
            allowed_prediction_roots=[prediction_root],
            forbidden_source_paths=[],
        )
        assert not report.certified
        assert any("missing sample IDs" in error for error in report.errors)


def test_single_fold_authority_is_never_certified(tmp_path: Path) -> None:
    record = _record(tmp_path)
    report = audit_verified_oof_records(
        [record],
        authoritative_sample_folds={"sample-a": 0},
        allowed_prediction_roots=[tmp_path / "predictions"],
        forbidden_source_paths=[],
    )
    assert not report.certified
    assert any("fold coverage" in error for error in report.errors)


def test_extra_and_authoritative_fold_mismatch_are_rejected(tmp_path: Path) -> None:
    records, sample_folds, prediction_root = _full_five_fold_records(tmp_path)
    missing_authority = dict(sample_folds)
    missing_authority.pop("sample-4")
    extra = audit_verified_oof_records(
        records,
        authoritative_sample_folds=missing_authority,
        allowed_prediction_roots=[prediction_root],
        forbidden_source_paths=[],
    )
    assert not extra.certified
    assert any("unexpected sample IDs" in error for error in extra.errors)

    mismatched = dict(sample_folds)
    mismatched["sample-0"] = 1
    mismatch = audit_verified_oof_records(
        records,
        authoritative_sample_folds=mismatched,
        allowed_prediction_roots=[prediction_root],
        forbidden_source_paths=[],
    )
    assert not mismatch.certified
    assert any("authoritative fold" in error for error in mismatch.errors)
