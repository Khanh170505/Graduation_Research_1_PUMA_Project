from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from puma_research.provenance import canonical_sha256, sha256_path
from puma_research.provenance_v2 import (
    ExperimentRecordV2,
    LEDGER_V2_COLUMNS,
    append_experiment_record_v2,
    build_bound_protocol_report,
    build_bound_protocol_report_v3,
    capture_environment,
    expected_validation_sample_ids,
    read_experiment_ledger_v2,
    snapshot_path_manifest,
    write_bound_protocol_report_exclusive,
    _experiment_ledger_lock,
)
from puma_research.path_identity import canonical_path_identity, same_path
from puma_research.protocol_registry import (
    PROTOCOL_VERSION,
    get_evaluator_spec,
    split_id_for_fold,
)


def _load_object(path: Path, label: str) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"invalid {label} JSON: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return value


def _register_evaluation_legacy(
    *,
    ledger_path: str | Path,
    record_id: str,
    training_record_id: str,
    checkpoint_path: str | Path,
    predictions_path: str | Path,
    report_path: str | Path,
    bound_report_path: str | Path,
    gate_path: str | Path = "",
    evaluator_revision: str,
    metric_schema_version: str,
) -> ExperimentRecordV2:
    """Verify immutable evaluation artifacts and append one evaluation event."""

    ledger = Path(ledger_path)
    records = read_experiment_ledger_v2(ledger, verify_paths=True)
    matches = [record for record in records if record.record_id == training_record_id]
    if len(matches) != 1:
        raise ValueError("training record_id was not found exactly once")
    training = matches[0]
    if training.record_type != "training" or training.status != "completed":
        raise ValueError("evaluation requires one completed training record")

    checkpoint = Path(checkpoint_path).resolve()
    predictions = Path(predictions_path).resolve()
    report = Path(report_path).resolve()
    bound_report = Path(bound_report_path).resolve()
    gate = Path(gate_path).resolve() if str(gate_path) else None
    if not checkpoint.is_file() or not predictions.is_dir() or not report.is_file():
        raise ValueError("checkpoint, predictions directory, and protocol report must exist")
    report_payload = _load_object(report, "protocol report")
    protocol_version = str(report_payload.get("protocol_version", ""))
    if protocol_version != PROTOCOL_VERSION:
        raise ValueError("unsupported protocol report identity")
    supported = get_evaluator_spec("tissue")
    if (
        evaluator_revision != supported.evaluator_revision
        or metric_schema_version != supported.metric_schema_version
    ):
        raise ValueError("unsupported evaluator/schema identity")
    bound_payload = build_bound_protocol_report(
        original_report_path=report,
        predictions_path=predictions,
        sample_ids=expected_validation_sample_ids(training),
        evaluator_revision=evaluator_revision,
        metric_schema_version=metric_schema_version,
    )
    metadata = _load_object(predictions / "prediction_metadata.json", "prediction metadata")
    metrics = report_payload.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError("protocol report metrics must be an object")
    per_class = metrics.get("per_class")
    if not isinstance(per_class, dict):
        raise ValueError("protocol report per_class must be an object")
    per_class_dice: dict[str, float] = {}
    for name, value in per_class.items():
        if not isinstance(name, str) or not isinstance(value, dict):
            raise ValueError("protocol report per_class schema mismatch")
        dice = value.get("dice")
        if isinstance(dice, bool) or not isinstance(dice, (int, float)):
            raise ValueError("protocol report per_class dice must be numeric")
        per_class_dice[name] = float(dice)
    primary_score = metrics.get("average_micro_dice")
    if isinstance(primary_score, bool) or not isinstance(primary_score, (int, float)):
        raise ValueError("protocol report average_micro_dice must be numeric")
    root = Path(__file__).resolve().parents[1]
    snapshot_id = canonical_sha256({"record_id": record_id})[:20]
    code_manifest, code_fingerprint = snapshot_path_manifest(
        {
            "scripts/register_evaluation_v2.py": Path(__file__),
            "scripts/evaluate_tissue_protocol_fold.py": root
            / "scripts"
            / "evaluate_tissue_protocol_fold.py",
            "scripts/predict_tissue.py": root / "scripts" / "predict_tissue.py",
            "src/puma_research/tissue_metrics.py": root
            / "src"
            / "puma_research"
            / "tissue_metrics.py",
            "src/puma_research/provenance_v2.py": root
            / "src"
            / "puma_research"
            / "provenance_v2.py",
        },
        ledger.parent / "provenance_v2" / "evaluations" / snapshot_id / "code",
    )
    environment, environment_fingerprint = capture_environment()
    runtime = metadata.get("runtime_seconds")
    allocated = metadata.get("peak_cuda_allocated_mb")
    reserved = metadata.get("peak_cuda_reserved_mb")
    for field, value in (
        ("runtime_seconds", runtime),
        ("peak_cuda_allocated_mb", allocated),
        ("peak_cuda_reserved_mb", reserved),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"prediction metadata {field} must be numeric")
    record = replace(
        training,
        record_id=record_id,
        record_type="evaluation",
        upstream_record_id=training.record_id,
        status="completed",
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        split_id=split_id_for_fold(training.fold),
        score_scope=training.score_scope,
        aggregation_method=supported.aggregation_method.value,
        base_prediction_id=training.run_id,
        evaluator_revision=evaluator_revision,
        metric_schema_version=metric_schema_version,
        checkpoint_path=str(checkpoint),
        checkpoint_sha256=sha256_path(checkpoint),
        predictions_path=str(predictions),
        predictions_sha256=sha256_path(predictions),
        protocol_report_path=str(bound_report),
        protocol_report_sha256="",
        gate_path=str(gate) if gate else "",
        gate_sha256=sha256_path(gate) if gate else "",
        code_fingerprint=code_fingerprint,
        code_manifest=code_manifest,
        environment_fingerprint=environment_fingerprint,
        environment=environment,
        determinism_status="disabled",
        nondeterminism_warnings=[],
        runtime_seconds=float(runtime),
        peak_cuda_allocated_mb=float(allocated),
        peak_cuda_reserved_mb=float(reserved),
        gpu_name=str(metadata.get("gpu_name", "")),
        primary_metric="average_micro_dice",
        primary_score=float(primary_score),
        per_class_metrics=per_class_dice,
        failure_reason="",
    )
    write_bound_protocol_report_exclusive(bound_report, bound_payload)
    record = replace(record, protocol_report_sha256=sha256_path(bound_report))
    append_experiment_record_v2(ledger, record)
    return record


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value, indent=2, sort_keys=True, ensure_ascii=False
    ).encode("utf-8")


def _write_exclusive_fsynced(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def _record_from_journal_row(value: object) -> ExperimentRecordV2:
    if not isinstance(value, dict):
        raise ValueError("evaluation publication record row is invalid")
    return ExperimentRecordV2.from_row(
        {key: str(value[key]) for key in LEDGER_V2_COLUMNS}
    )


def _request_fingerprint(
    *,
    ledger: Path,
    record_id: str,
    training_record_id: str,
    checkpoint: Path,
    predictions: Path,
    report: Path,
    bound_report: Path,
    gate: Path | None,
    task: str,
    track: int,
) -> str:
    return canonical_sha256(
        {
            "schema_version": "puma_evaluation_publication_request_v1",
            "ledger": canonical_path_identity(ledger),
            "record_id": record_id,
            "training_record_id": training_record_id,
            "checkpoint_path": canonical_path_identity(checkpoint),
            "checkpoint_sha256": sha256_path(checkpoint),
            "predictions_path": canonical_path_identity(predictions),
            "predictions_sha256": sha256_path(predictions),
            "report_path": canonical_path_identity(report),
            "report_sha256": sha256_path(report),
            "bound_report_path": canonical_path_identity(bound_report),
            "gate_path": canonical_path_identity(gate) if gate else "",
            "gate_sha256": sha256_path(gate) if gate else "",
            "task": task,
            "track": track,
        }
    )


def _register_evaluation_current(
    *,
    ledger_path: str | Path,
    record_id: str,
    training_record_id: str,
    checkpoint_path: str | Path,
    predictions_path: str | Path,
    report_path: str | Path,
    bound_report_path: str | Path,
    gate_path: str | Path,
    evaluator_revision: str,
    metric_schema_version: str,
    task: str,
    track: int,
    failure_injector: object | None = None,
) -> ExperimentRecordV2:
    """Publish a bound-report-v3 and ledger row as one recoverable operation."""

    ledger = Path(ledger_path).resolve(strict=False)
    checkpoint = Path(checkpoint_path).resolve(strict=False)
    predictions = Path(predictions_path).resolve(strict=False)
    report = Path(report_path).resolve(strict=False)
    bound_report = Path(bound_report_path).resolve(strict=False)
    gate = Path(gate_path).resolve(strict=False) if str(gate_path) else None
    for path, label, kind in (
        (checkpoint, "checkpoint", "file"),
        (predictions, "predictions", "dir"),
        (report, "protocol report", "file"),
    ):
        if (kind == "file" and not path.is_file()) or (
            kind == "dir" and not path.is_dir()
        ):
            raise ValueError(f"{label} does not exist")
    spec = get_evaluator_spec(task, track=track if task == "nuclei" else None)
    if evaluator_revision != spec.evaluator_revision or metric_schema_version != spec.metric_schema_version:
        raise ValueError("unsupported task-dispatched evaluator/schema identity")
    fingerprint = _request_fingerprint(
        ledger=ledger,
        record_id=record_id,
        training_record_id=training_record_id,
        checkpoint=checkpoint,
        predictions=predictions,
        report=report,
        bound_report=bound_report,
        gate=gate,
        task=task,
        track=track,
    )
    journal = bound_report.with_name(bound_report.name + ".publication.json")
    publication_guard = ledger.with_name(ledger.name + ".evaluation-publication")

    def fail(stage: str) -> None:
        if callable(failure_injector):
            failure_injector(stage)

    with _experiment_ledger_lock(
        publication_guard, timeout_seconds=10.0, version=26
    ):
        stored_journal: dict[str, object] | None = None
        if journal.exists():
            stored_journal = _load_object(journal, "evaluation publication journal")
            if (
                stored_journal.get("schema_version")
                != "puma_evaluation_publication_v1"
                or stored_journal.get("request_fingerprint") != fingerprint
            ):
                raise ValueError("non-identical evaluation publication journal collision")

        records = read_experiment_ledger_v2(ledger, verify_paths=True)
        existing = [item for item in records if item.record_id == record_id]
        if existing:
            if len(existing) != 1:
                raise ValueError("evaluation record_id collision")
            if stored_journal is not None:
                intended = _record_from_journal_row(stored_journal["record_row"])
                if existing[0].to_row() != intended.to_row():
                    raise ValueError("non-identical evaluation record collision")
                journal.unlink()
                return existing[0]
            observed = existing[0]
            bound_existing = _load_object(bound_report, "existing bound protocol report")
            original_ref = bound_existing.get("original_report")
            prediction_ref = bound_existing.get("predictions")
            checkpoint_ref = bound_existing.get("checkpoint")
            request_matches_bound = (
                bound_existing.get("task") == task
                and bound_existing.get("track") == track
                and bound_existing.get("evaluator_revision") == evaluator_revision
                and bound_existing.get("metric_schema_version") == metric_schema_version
                and isinstance(original_ref, dict)
                and same_path(str(original_ref.get("path", "")), report)
                and original_ref.get("sha256") == sha256_path(report)
                and isinstance(prediction_ref, dict)
                and same_path(str(prediction_ref.get("path", "")), predictions)
                and prediction_ref.get("sha256") == sha256_path(predictions)
                and isinstance(checkpoint_ref, dict)
                and same_path(str(checkpoint_ref.get("path", "")), checkpoint)
                and checkpoint_ref.get("sha256") == sha256_path(checkpoint)
            )
            if (
                request_matches_bound
                and
                observed.upstream_record_id == training_record_id
                and same_path(observed.checkpoint_path, checkpoint)
                and observed.checkpoint_sha256 == sha256_path(checkpoint)
                and same_path(observed.predictions_path, predictions)
                and observed.predictions_sha256 == sha256_path(predictions)
                and same_path(observed.protocol_report_path, bound_report)
                and (not gate or same_path(observed.gate_path, gate))
            ):
                return observed
            raise ValueError("non-identical evaluation record request collision")

        if stored_journal is not None:
            bound_payload = stored_journal.get("bound_payload")
            row = stored_journal.get("record_row")
            if not isinstance(bound_payload, dict) or not isinstance(row, dict):
                raise ValueError("evaluation publication journal payload is invalid")
            record = _record_from_journal_row(row)
        else:
            matches = [item for item in records if item.record_id == training_record_id]
            if len(matches) != 1:
                raise ValueError("training record_id was not found exactly once")
            training = matches[0]
            if (
                training.record_type != "training"
                or training.status != "completed"
                or training.task != task
                or training.track != track
            ):
                raise ValueError("evaluation requires matching completed training")
            bound_payload = build_bound_protocol_report_v3(
                ledger_path=ledger,
                training=training,
                original_report_path=report,
                predictions_path=predictions,
                checkpoint_path=checkpoint,
            )
            report_payload = _load_object(report, "protocol report")
            metadata = _load_object(
                predictions / "prediction_metadata.json", "prediction metadata"
            )
            if task == "tissue":
                metrics = report_payload["metrics"]
                primary_metric = "average_micro_dice"
                primary_score = float(metrics[primary_metric])
                per_class_metrics = {
                    name: float(value["dice"])
                    for name, value in metrics["per_class"].items()
                }
            else:
                official = report_payload["official_per_roi"]
                primary_metric = "official_per_roi.macro_f1"
                primary_score = float(official["macro_f1"])
                per_class_metrics = {
                    str(name): float(value)
                    for name, value in official["f1_per_class"].items()
                }
            root = Path(__file__).resolve().parents[1]
            snapshot_id = canonical_sha256({"record_id": record_id})[:20]
            code_paths = {
                "scripts/register_evaluation_v2.py": Path(__file__),
                "src/puma_research/provenance_v2.py": root / "src/puma_research/provenance_v2.py",
                "src/puma_research/path_identity.py": root / "src/puma_research/path_identity.py",
            }
            if task == "tissue":
                code_paths.update(
                    {
                        "scripts/evaluate_tissue_protocol_fold.py": root / "scripts/evaluate_tissue_protocol_fold.py",
                        "scripts/predict_tissue.py": root / "scripts/predict_tissue.py",
                        "src/puma_research/tissue_metrics.py": root / "src/puma_research/tissue_metrics.py",
                    }
                )
            else:
                code_paths.update(
                    {
                        "scripts/evaluate_nuclei_official_fold.py": root / "scripts/evaluate_nuclei_official_fold.py",
                        "src/puma_research/official_evaluator_adapter.py": root / "src/puma_research/official_evaluator_adapter.py",
                    }
                )
            code_manifest, code_fingerprint = snapshot_path_manifest(
                code_paths,
                ledger.parent / "provenance_v2" / "evaluations" / snapshot_id / "code",
            )
            environment, environment_fingerprint = capture_environment()
            numeric = {}
            for field in (
                "runtime_seconds",
                "peak_cuda_allocated_mb",
                "peak_cuda_reserved_mb",
            ):
                value = metadata.get(field)
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(f"prediction metadata {field} must be numeric")
                numeric[field] = float(value)
            bound_bytes = _canonical_bytes(bound_payload)
            record = replace(
                training,
                record_id=record_id,
                record_type="evaluation",
                upstream_record_id=training.record_id,
                status="completed",
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                split_id=split_id_for_fold(training.fold),
                aggregation_method=spec.aggregation_method.value,
                base_prediction_id=training.run_id,
                evaluator_revision=spec.evaluator_revision,
                metric_schema_version=spec.metric_schema_version,
                checkpoint_path=str(checkpoint),
                checkpoint_sha256=sha256_path(checkpoint),
                predictions_path=str(predictions),
                predictions_sha256=sha256_path(predictions),
                protocol_report_path=str(bound_report),
                protocol_report_sha256=hashlib.sha256(
                    bound_report.name.encode("utf-8") + bound_bytes
                ).hexdigest(),
                gate_path=str(gate) if gate else "",
                gate_sha256=sha256_path(gate) if gate else "",
                code_fingerprint=code_fingerprint,
                code_manifest=code_manifest,
                environment_fingerprint=environment_fingerprint,
                environment=environment,
                determinism_status="disabled",
                nondeterminism_warnings=[],
                runtime_seconds=numeric["runtime_seconds"],
                peak_cuda_allocated_mb=numeric["peak_cuda_allocated_mb"],
                peak_cuda_reserved_mb=numeric["peak_cuda_reserved_mb"],
                gpu_name=str(metadata.get("gpu_name", "")),
                primary_metric=primary_metric,
                primary_score=primary_score,
                per_class_metrics=per_class_metrics,
                failure_reason="",
            )
            stored_journal = {
                "schema_version": "puma_evaluation_publication_v1",
                "request_fingerprint": fingerprint,
                "bound_report_path": str(bound_report),
                "bound_payload": bound_payload,
                "record_row": record.to_row(),
            }
            _write_exclusive_fsynced(journal, _canonical_bytes(stored_journal))
            fail("after_journal")

        bound_bytes = _canonical_bytes(bound_payload)
        if bound_report.exists():
            if bound_report.read_bytes() != bound_bytes:
                raise ValueError("non-identical bound report collision")
        else:
            write_bound_protocol_report_exclusive(bound_report, bound_payload)
        fail("after_bound_report")
        append_experiment_record_v2(ledger, record)
        fail("after_ledger_append")
        journal.unlink(missing_ok=True)
        return record


def register_evaluation(
    *,
    ledger_path: str | Path,
    record_id: str,
    training_record_id: str,
    checkpoint_path: str | Path,
    predictions_path: str | Path,
    report_path: str | Path,
    bound_report_path: str | Path,
    gate_path: str | Path = "",
    evaluator_revision: str,
    metric_schema_version: str,
    task: str | None = None,
    track: int | None = None,
    failure_injector: object | None = None,
) -> ExperimentRecordV2:
    if task is None and track is None:
        return _register_evaluation_legacy(
            ledger_path=ledger_path,
            record_id=record_id,
            training_record_id=training_record_id,
            checkpoint_path=checkpoint_path,
            predictions_path=predictions_path,
            report_path=report_path,
            bound_report_path=bound_report_path,
            gate_path=gate_path,
            evaluator_revision=evaluator_revision,
            metric_schema_version=metric_schema_version,
        )
    if not isinstance(task, str) or type(track) is not int:
        raise ValueError("current evaluation registration requires task and track")
    return _register_evaluation_current(
        ledger_path=ledger_path,
        record_id=record_id,
        training_record_id=training_record_id,
        checkpoint_path=checkpoint_path,
        predictions_path=predictions_path,
        report_path=report_path,
        bound_report_path=bound_report_path,
        gate_path=gate_path,
        evaluator_revision=evaluator_revision,
        metric_schema_version=metric_schema_version,
        task=task,
        track=track,
        failure_injector=failure_injector,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ledger-v2", required=True)
    parser.add_argument("--record-id", required=True)
    parser.add_argument("--training-record-id", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--bound-report", required=True)
    parser.add_argument("--gate", default="")
    parser.add_argument("--task", choices=("tissue", "nuclei"), required=True)
    parser.add_argument("--track", type=int, choices=(1, 2), required=True)
    parser.add_argument("--evaluator-revision", required=True)
    parser.add_argument("--metric-schema-version", required=True)
    args = parser.parse_args(argv)
    record = register_evaluation(
        ledger_path=args.ledger_v2,
        record_id=args.record_id,
        training_record_id=args.training_record_id,
        checkpoint_path=args.checkpoint,
        predictions_path=args.predictions,
        report_path=args.report,
        bound_report_path=args.bound_report,
        gate_path=args.gate,
        evaluator_revision=args.evaluator_revision,
        metric_schema_version=args.metric_schema_version,
        task=args.task,
        track=args.track,
    )
    print(json.dumps(record.to_row(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
