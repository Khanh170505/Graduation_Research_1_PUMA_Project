"""Registry-dispatched root-of-trust validation for future OOF context."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Iterable, Mapping

import torch

from .nuclei_producer import validate_nuclei_composite_checkpoint
from .path_identity import is_path_within, same_path
from .provenance import canonical_sha256, sha256_path
from .provenance_v2 import (
    ExperimentRecordV2,
    _prediction_metadata_for_task,
    expected_validation_sample_ids,
    read_experiment_ledger_v2,
    validate_declared_training_checkpoint,
)
from .protocol_registry import (
    get_oof_producer_spec,
    resolve_trusted_heldout_fold,
    split_id_for_fold,
)


VERIFIED_OOF_SCHEMA = "puma_oof_v3"
_SHA = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class VerifiedOOFRecord:
    schema_version: str
    created_at_utc: str
    sample_id: str
    source_kind: str
    consumer_task: str
    producer_ledger_path: str
    producer_ledger_sha256: str
    producer_record_id: str
    producer_row_sha256: str
    producer_task: str
    producer_track: int
    producer_model: str
    producer_run_id: str
    producer_schema_version: str
    prediction_schema_version: str
    prediction_content_type: str
    checkpoint_path: str
    checkpoint_sha256: str
    prediction_path: str
    prediction_sha256: str
    prediction_metadata_path: str
    prediction_metadata_sha256: str
    fold_manifest_path: str
    fold_manifest_sha256: str
    heldout_fold: int
    split_id: str
    training_folds: list[int]
    expected_sample_ids: list[str]
    expected_sample_ids_sha256: str

    @classmethod
    def from_dict(cls, value: object) -> "VerifiedOOFRecord":
        if not isinstance(value, dict):
            raise ValueError("verified OOF record must be a JSON object")
        expected = {field.name for field in fields(cls)}
        if set(value) != expected:
            raise ValueError(
                f"verified OOF schema mismatch: missing={sorted(expected - set(value))}, "
                f"unknown={sorted(set(value) - expected)}"
            )
        return cls(**value)


@dataclass(frozen=True)
class VerifiedOOFAuditReport:
    passed: bool
    certified: bool
    records: int
    verified_producer_records: int
    unique_samples: int
    authoritative_fold_mapping_used: bool
    authoritative_fold_mapping_size: int
    authoritative_fold_matches: int
    expected_folds: list[int]
    covered_folds: list[int]
    errors: list[str]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def load_verified_oof_manifest(path: str | Path) -> list[VerifiedOOFRecord]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"verified OOF manifest is invalid JSON: {exc}") from exc
    if not isinstance(payload, list):
        raise ValueError("verified OOF manifest must be a JSON list")
    return [VerifiedOOFRecord.from_dict(value) for value in payload]


def build_verified_oof_records(
    *,
    producer_ledger_path: str | Path,
    producer_record_id: str,
    checkpoint_path: str | Path,
    prediction_path: str | Path,
    consumer_task: str,
) -> list[VerifiedOOFRecord]:
    """Materialize per-sample OOF v3 records from an immutable producer row."""

    ledger = Path(producer_ledger_path).resolve(strict=False)
    checkpoint = Path(checkpoint_path).resolve(strict=False)
    prediction = Path(prediction_path).resolve(strict=False)
    if not ledger.is_file() or not prediction.is_dir():
        raise ValueError("producer ledger and prediction directory must exist")
    rows = read_experiment_ledger_v2(ledger, verify_paths=True)
    matches = [row for row in rows if row.record_id == producer_record_id]
    if len(matches) != 1:
        raise ValueError("producer training record_id was not found exactly once")
    training = matches[0]
    if training.record_type != "training" or training.status != "completed":
        raise ValueError("producer row is not completed training")
    if not consumer_task or consumer_task == training.task:
        raise ValueError("verified OOF consumer task must be distinct")
    spec = get_oof_producer_spec(
        training.task,
        track=training.track if training.task == "nuclei" else None,
    )
    if not spec.supported:
        raise ValueError("OOF producer task/track is registered but not verifiable")
    checkpoint_sha = sha256_path(checkpoint)
    validate_declared_training_checkpoint(training, checkpoint, checkpoint_sha)
    checkpoint_payload = _safe_checkpoint(checkpoint)
    if checkpoint_payload.get("producer_schema_version") != spec.producer_schema_version:
        raise ValueError("producer checkpoint schema version mismatch")
    if training.task == "nuclei":
        validate_nuclei_composite_checkpoint(
            checkpoint_payload,
            requested_fold=training.fold,
            requested_track=training.track,
        )
    heldout = resolve_trusted_heldout_fold(checkpoint_payload)
    if heldout != training.fold:
        raise ValueError("heldout fold is not derived from checkpoint/training lineage")
    split = split_id_for_fold(heldout)
    training_folds = sorted(set(spec.registered_folds) - {heldout})
    expected_ids = expected_validation_sample_ids(training)
    expected_ids_sha = canonical_sha256(
        {
            "schema_version": "puma_bound_protocol_sample_ids_v1",
            "sample_ids": expected_ids,
        }
    )
    fold_manifest, fold_manifest_sha = _workspace_fold_manifest(training)
    prediction_metadata = prediction / "prediction_metadata.json"
    metadata, prediction_schema, content_type = _prediction_metadata_for_task(
        task=training.task,
        track=training.track,
        predictions=prediction,
        expected_sample_ids=expected_ids,
        checkpoint_path=checkpoint,
        checkpoint_sha256=checkpoint_sha,
        effective_config_sha256=training.effective_config_sha256,
        fold=heldout,
    )
    if prediction_schema != spec.prediction_schema_version or content_type != spec.prediction_content_type:
        raise ValueError("OOF prediction validator dispatch identity mismatch")
    if metadata.get("split_id") != split or metadata.get("training_folds") != training_folds:
        raise ValueError("OOF prediction metadata split/training folds mismatch")
    if metadata.get("producer_record_id") != training.record_id:
        raise ValueError("OOF prediction metadata producer record mismatch")
    created = datetime.now(timezone.utc).isoformat()
    common = {
        "schema_version": VERIFIED_OOF_SCHEMA,
        "created_at_utc": created,
        "source_kind": "model_prediction",
        "consumer_task": consumer_task,
        "producer_ledger_path": str(ledger),
        "producer_ledger_sha256": sha256_path(ledger),
        "producer_record_id": training.record_id,
        "producer_row_sha256": canonical_sha256(training.to_row()),
        "producer_task": training.task,
        "producer_track": training.track,
        "producer_model": training.model,
        "producer_run_id": training.run_id,
        "producer_schema_version": spec.producer_schema_version,
        "prediction_schema_version": prediction_schema,
        "prediction_content_type": content_type,
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": checkpoint_sha,
        "prediction_path": str(prediction),
        "prediction_sha256": sha256_path(prediction),
        "prediction_metadata_path": str(prediction_metadata),
        "prediction_metadata_sha256": sha256_path(prediction_metadata),
        "fold_manifest_path": str(fold_manifest.resolve(strict=False)),
        "fold_manifest_sha256": fold_manifest_sha,
        "heldout_fold": heldout,
        "split_id": split,
        "training_folds": training_folds,
        "expected_sample_ids": expected_ids,
        "expected_sample_ids_sha256": expected_ids_sha,
    }
    return [
        VerifiedOOFRecord(sample_id=sample_id, **common) for sample_id in expected_ids
    ]


def evaluate_authoritative_oof_coverage(
    validated_sample_folds: Iterable[tuple[str, int]],
    authoritative_sample_folds: Mapping[str, int],
) -> dict[str, object]:
    """Measure exact sample and five-fold coverage after producer validation."""

    errors: list[str] = []
    observed: dict[str, int] = {}
    duplicates: set[str] = set()
    for sample_id, fold in validated_sample_folds:
        if sample_id in observed:
            duplicates.add(sample_id)
        observed[sample_id] = fold
    if duplicates:
        errors.append(f"duplicate sample IDs: {sorted(duplicates)}")
    expected_samples = set(authoritative_sample_folds)
    observed_samples = set(observed)
    missing = sorted(expected_samples - observed_samples)
    unexpected = sorted(observed_samples - expected_samples)
    if missing:
        errors.append(f"missing sample IDs: {missing}")
    if unexpected:
        errors.append(f"unexpected sample IDs: {unexpected}")
    mismatched = sorted(
        sample_id
        for sample_id in expected_samples & observed_samples
        if observed[sample_id] != authoritative_sample_folds[sample_id]
    )
    if mismatched:
        errors.append(f"authoritative fold mismatch for sample IDs: {mismatched}")
    expected_folds = list(range(5))
    covered_folds = sorted(set(observed.values()))
    if covered_folds != expected_folds:
        errors.append(
            "verified OOF fold coverage mismatch: "
            f"expected {expected_folds}, covered {covered_folds}"
        )
    return {
        "passed": not errors,
        "authoritative_sample_count": len(authoritative_sample_folds),
        "observed_sample_count": len(observed),
        "authoritative_fold_matches": len(
            (expected_samples & observed_samples) - set(mismatched)
        ),
        "expected_folds": expected_folds,
        "covered_folds": covered_folds,
        "errors": sorted(set(errors)),
    }


def _sha(value: object, field: str) -> str:
    if not isinstance(value, str) or _SHA.fullmatch(value) is None:
        raise ValueError(f"{field} must be an exact lowercase SHA-256")
    return value


def _workspace_fold_manifest(training: ExperimentRecordV2) -> tuple[Path, str]:
    entries = training.workspace_manifest.get("entries")
    if not isinstance(entries, list):
        raise ValueError("producer workspace manifest entries are invalid")
    for logical in ("folds", "tissue_manifest", "evaluation_manifest"):
        matches = [
            entry
            for entry in entries
            if isinstance(entry, dict) and entry.get("logical_path") == logical
        ]
        if len(matches) == 1:
            path = Path(str(matches[0].get("path", "")))
            digest = str(matches[0].get("sha256", ""))
            if not path.is_file() or sha256_path(path) != digest:
                raise ValueError("producer authoritative fold manifest hash mismatch")
            return path, digest
    raise ValueError("producer authoritative fold manifest is missing")


def _safe_checkpoint(path: Path) -> dict[str, object]:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError("producer checkpoint cannot be safely loaded") from exc
    if not isinstance(payload, dict):
        raise ValueError("producer checkpoint payload must be a mapping")
    return payload


def _validate_one(
    record: VerifiedOOFRecord,
    *,
    allowed_prediction_roots: Iterable[str | Path],
    authoritative_sample_folds: Mapping[str, int],
    forbidden_source_paths: Iterable[str | Path],
) -> int:
    if record.schema_version != VERIFIED_OOF_SCHEMA:
        raise ValueError("verified OOF schema version mismatch")
    if record.source_kind != "model_prediction":
        raise ValueError("verified OOF source_kind must be model_prediction")
    if not record.consumer_task or record.consumer_task == record.producer_task:
        raise ValueError("verified OOF consumer task must be distinct")
    authoritative_fold = authoritative_sample_folds.get(record.sample_id)
    if authoritative_fold is None:
        raise ValueError("OOF sample is absent from authoritative fold mapping")
    if record.heldout_fold != authoritative_fold:
        raise ValueError("OOF heldout fold differs from authoritative fold mapping")
    for field in (
        "producer_ledger_sha256",
        "producer_row_sha256",
        "checkpoint_sha256",
        "prediction_sha256",
        "prediction_metadata_sha256",
        "fold_manifest_sha256",
        "expected_sample_ids_sha256",
    ):
        _sha(getattr(record, field), field)
    spec = get_oof_producer_spec(
        record.producer_task,
        track=record.producer_track if record.producer_task == "nuclei" else None,
    )
    if not spec.supported:
        raise ValueError("OOF producer task/track is registered but not verifiable")
    if (
        record.producer_schema_version != spec.producer_schema_version
        or record.prediction_schema_version != spec.prediction_schema_version
        or record.prediction_content_type != spec.prediction_content_type
    ):
        raise ValueError("OOF producer schema/content identity mismatch")

    ledger = Path(record.producer_ledger_path)
    if not ledger.is_file() or sha256_path(ledger) != record.producer_ledger_sha256:
        raise ValueError("producer ledger path/hash mismatch")
    rows = read_experiment_ledger_v2(ledger, verify_paths=True)
    matches = [row for row in rows if row.record_id == record.producer_record_id]
    if len(matches) != 1:
        raise ValueError("producer training record_id was not found exactly once")
    training = matches[0]
    if training.record_type != "training" or training.status != "completed":
        raise ValueError("producer row is not completed training")
    if canonical_sha256(training.to_row()) != record.producer_row_sha256:
        raise ValueError("producer ledger row identity mismatch")
    expected_identity = {
        "producer_task": training.task,
        "producer_track": training.track,
        "producer_model": training.model,
        "producer_run_id": training.run_id,
    }
    for field, expected in expected_identity.items():
        if getattr(record, field) != expected:
            raise ValueError(f"{field} does not match completed training row")

    checkpoint = Path(record.checkpoint_path)
    validate_declared_training_checkpoint(
        training, checkpoint, record.checkpoint_sha256
    )
    checkpoint_payload = _safe_checkpoint(checkpoint)
    if checkpoint_payload.get("producer_schema_version") != spec.producer_schema_version:
        raise ValueError("producer checkpoint schema version mismatch")
    if training.task == "nuclei":
        validate_nuclei_composite_checkpoint(
            checkpoint_payload,
            requested_fold=training.fold,
            requested_track=training.track,
        )
    heldout = resolve_trusted_heldout_fold(checkpoint_payload)
    if heldout != training.fold or record.heldout_fold != heldout:
        raise ValueError("heldout fold is not derived from checkpoint/training lineage")
    split = split_id_for_fold(heldout)
    if record.split_id != split:
        raise ValueError("OOF split identity mismatch")
    derived_training_folds = sorted(set(spec.registered_folds) - {heldout})
    if record.training_folds != derived_training_folds:
        raise ValueError("OOF training folds are not derived from the heldout fold")

    fold_manifest, fold_manifest_sha = _workspace_fold_manifest(training)
    if (
        not same_path(record.fold_manifest_path, fold_manifest)
        or record.fold_manifest_sha256 != fold_manifest_sha
    ):
        raise ValueError("authoritative fold manifest identity mismatch")
    expected_ids = expected_validation_sample_ids(training)
    authoritative_fold_ids = sorted(
        sample_id
        for sample_id, fold in authoritative_sample_folds.items()
        if fold == heldout
    )
    if expected_ids != authoritative_fold_ids:
        raise ValueError(
            "producer validation samples differ from authoritative heldout fold"
        )
    if record.expected_sample_ids != expected_ids:
        raise ValueError("OOF expected sample IDs mismatch")
    expected_ids_sha = canonical_sha256(
        {"schema_version": "puma_bound_protocol_sample_ids_v1", "sample_ids": expected_ids}
    )
    if record.expected_sample_ids_sha256 != expected_ids_sha:
        raise ValueError("OOF expected sample IDs hash mismatch")
    if record.sample_id not in expected_ids:
        raise ValueError("OOF sample is not in the heldout fold")

    prediction = Path(record.prediction_path)
    if not prediction.is_dir() or sha256_path(prediction) != record.prediction_sha256:
        raise ValueError("OOF prediction directory path/hash mismatch")
    roots = list(allowed_prediction_roots)
    if not roots or not any(is_path_within(prediction, root) for root in roots):
        raise ValueError("OOF prediction directory is outside allowed roots")
    forbidden = list(forbidden_source_paths)
    if any(same_path(prediction, source) for source in forbidden):
        raise ValueError("OOF prediction directory is a forbidden ground-truth source")
    metadata_path = prediction / "prediction_metadata.json"
    if (
        not same_path(record.prediction_metadata_path, metadata_path)
        or not metadata_path.is_file()
        or sha256_path(metadata_path) != record.prediction_metadata_sha256
    ):
        raise ValueError("OOF prediction metadata path/hash mismatch")
    if any(same_path(metadata_path, source) for source in forbidden):
        raise ValueError("OOF prediction metadata is a forbidden ground-truth source")
    if any(
        same_path(path, source)
        for path in prediction.iterdir()
        for source in forbidden
    ):
        raise ValueError("OOF prediction content reuses a forbidden ground-truth path")
    metadata, schema, content_type = _prediction_metadata_for_task(
        task=record.producer_task,
        track=record.producer_track,
        predictions=prediction,
        expected_sample_ids=expected_ids,
        checkpoint_path=checkpoint,
        checkpoint_sha256=record.checkpoint_sha256,
        effective_config_sha256=training.effective_config_sha256,
        fold=heldout,
    )
    if schema != record.prediction_schema_version or content_type != record.prediction_content_type:
        raise ValueError("OOF prediction validator dispatch identity mismatch")
    if metadata.get("split_id") != split:
        raise ValueError("OOF prediction metadata split mismatch")
    if metadata.get("training_folds") != derived_training_folds:
        raise ValueError("OOF prediction metadata training folds mismatch")
    if metadata.get("producer_record_id") != training.record_id:
        raise ValueError("OOF prediction metadata producer record mismatch")
    return heldout


def audit_verified_oof_records(
    records: list[VerifiedOOFRecord],
    *,
    authoritative_sample_folds: Mapping[str, int] | None = None,
    allowed_prediction_roots: Iterable[str | Path],
    forbidden_source_paths: Iterable[str | Path] = (),
) -> VerifiedOOFAuditReport:
    errors: list[str] = []
    authoritative: dict[str, int] = {}
    if not isinstance(authoritative_sample_folds, Mapping) or not authoritative_sample_folds:
        errors.append("verified OOF requires a non-empty authoritative sample fold mapping")
    else:
        for sample_id, fold in authoritative_sample_folds.items():
            if not isinstance(sample_id, str) or not sample_id.strip():
                errors.append("authoritative OOF sample IDs must be non-empty strings")
                continue
            if type(fold) is not int or fold not in range(5):
                errors.append(
                    f"authoritative OOF fold for {sample_id!r} must be an integer in 0-4"
                )
                continue
            authoritative[sample_id] = fold
    roots = list(allowed_prediction_roots)
    forbidden = list(forbidden_source_paths)
    if not roots:
        errors.append("verified OOF requires at least one allowed prediction root")
    seen: set[str] = set()
    validated_sample_folds: list[tuple[str, int]] = []
    fold_artifacts: dict[int, tuple[str, str, str, str, str]] = {}
    manifest_identity: tuple[str, int, str] | None = None
    verified = 0
    validation_cache: dict[str, tuple[bool, int | str]] = {}
    for index, record in enumerate(records):
        if record.sample_id in seen:
            errors.append(f"duplicate sample_id: {record.sample_id}")
        seen.add(record.sample_id)
        common = asdict(record)
        common.pop("sample_id", None)
        common.pop("created_at_utc", None)
        cache_key = canonical_sha256(common)
        cached = validation_cache.get(cache_key)
        try:
            if cached is None:
                heldout = _validate_one(
                    record,
                    allowed_prediction_roots=roots,
                    authoritative_sample_folds=authoritative,
                    forbidden_source_paths=forbidden,
                )
                validation_cache[cache_key] = (True, heldout)
            elif cached[0]:
                heldout = int(cached[1])
                if authoritative.get(record.sample_id) != heldout:
                    raise ValueError(
                        "OOF heldout fold differs from authoritative fold mapping"
                    )
                if record.sample_id not in record.expected_sample_ids:
                    raise ValueError("OOF sample is not in the heldout fold")
            else:
                raise ValueError(str(cached[1]))
        except Exception as exc:
            if cached is None:
                validation_cache[cache_key] = (False, str(exc))
            errors.append(f"record {index} {record.sample_id}: {exc}")
        else:
            verified += 1
            validated_sample_folds.append((record.sample_id, heldout))
            identity = (
                record.producer_task,
                record.producer_track,
                record.consumer_task,
            )
            if manifest_identity is None:
                manifest_identity = identity
            elif identity != manifest_identity:
                errors.append("verified OOF manifest mixes producer/consumer identities")
            artifact_identity = (
                record.producer_record_id,
                record.prediction_path,
                record.prediction_sha256,
                record.prediction_metadata_path,
                record.prediction_metadata_sha256,
            )
            previous = fold_artifacts.setdefault(heldout, artifact_identity)
            if previous != artifact_identity:
                errors.append(
                    f"verified OOF fold {heldout} mixes producer prediction artifacts"
                )
    if not records:
        errors.append("verified OOF manifest is empty")
    unexpected_manifest_samples = sorted(seen - set(authoritative))
    if unexpected_manifest_samples:
        errors.append(
            f"unexpected sample IDs: {unexpected_manifest_samples}"
        )
    coverage = evaluate_authoritative_oof_coverage(
        validated_sample_folds, authoritative
    )
    errors.extend(str(value) for value in coverage["errors"])
    expected_samples = set(authoritative)
    expected_folds = list(coverage["expected_folds"])
    covered_folds = list(coverage["covered_folds"])
    return VerifiedOOFAuditReport(
        passed=not errors,
        certified=(
            bool(records)
            and bool(authoritative)
            and seen == expected_samples
            and coverage["passed"] is True
            and not errors
        ),
        records=len(records),
        verified_producer_records=verified,
        unique_samples=len(seen),
        authoritative_fold_mapping_used=bool(authoritative),
        authoritative_fold_mapping_size=len(authoritative),
        authoritative_fold_matches=int(coverage["authoritative_fold_matches"]),
        expected_folds=expected_folds,
        covered_folds=covered_folds,
        errors=sorted(set(errors)),
    )
