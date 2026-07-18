from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable

from .protocol import ProtocolError, validate_oof_exclusion
from .path_identity import canonical_path_identity, is_path_within
from .provenance import sha256_path


OOF_SCHEMA_VERSION = "puma_oof_v2"
OOF_MODEL_PREDICTION_SOURCE = "model_prediction"
OOF_SUPPORTED_FOLDS = frozenset(range(5))

_SHA256_FIELDS = (
    "checkpoint_sha256",
    "prediction_sha256",
    "config_sha256",
    "preprocessing_sha256",
    "prediction_metadata_sha256",
)
_NON_EMPTY_STRING_FIELDS = (
    "schema_version",
    "created_at_utc",
    "sample_id",
    "task",
    "model_id",
    "checkpoint_path",
    "checkpoint_sha256",
    "prediction_path",
    "prediction_sha256",
    "label_mapping_version",
    "config_sha256",
    "preprocessing_sha256",
    "source_kind",
    "source_task",
    "consumer_task",
    "inference_run_id",
    "prediction_metadata_path",
    "prediction_metadata_sha256",
)
_PLAIN_INTEGER_FIELDS = ("sample_fold", "seed")
_METADATA_REQUIRED_FIELDS = {
    "inference_run_id",
    "checkpoint_path",
    "checkpoint_sha256",
    "config_sha256",
    "preprocessing_sha256",
    "fold",
    "training_folds",
    "predicted_sample_ids",
}
_SHA256_PATTERN = re.compile(r"[0-9a-fA-F]{64}\Z")


def _is_plain_non_empty_string(value: object) -> bool:
    return type(value) is str and bool(value.strip())


def _is_sha256(value: object) -> bool:
    return type(value) is str and _SHA256_PATTERN.fullmatch(value) is not None


def _validate_created_at_utc(value: str) -> None:
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError("created_at_utc must be a timezone-aware UTC ISO-8601 string") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise ValueError("created_at_utc must be a timezone-aware UTC ISO-8601 string")


def _validate_training_folds(value: object) -> list[int]:
    if type(value) is not list or not value:
        raise ValueError("training_folds must be a non-empty list of plain integers")
    for index, fold in enumerate(value):
        if type(fold) is not int:
            raise ValueError(f"training_folds[{index}] must be a plain integer")
        if fold not in OOF_SUPPORTED_FOLDS:
            raise ValueError(
                f"training_folds[{index}] must be in supported range 0-4"
            )
    if len(set(value)) != len(value):
        raise ValueError("training_folds must contain unique fold IDs")
    return value


@dataclass(frozen=True)
class OOFRecord:
    schema_version: str
    created_at_utc: str
    sample_id: str
    sample_fold: int
    task: str
    model_id: str
    training_folds: list[int]
    checkpoint_path: str
    checkpoint_sha256: str
    prediction_path: str
    prediction_sha256: str
    label_mapping_version: str
    config_sha256: str
    preprocessing_sha256: str
    source_kind: str
    source_task: str
    consumer_task: str
    inference_run_id: str
    prediction_metadata_path: str
    prediction_metadata_sha256: str
    seed: int

    def __post_init__(self) -> None:
        for field_name in _NON_EMPTY_STRING_FIELDS:
            if not _is_plain_non_empty_string(getattr(self, field_name)):
                raise ValueError(f"{field_name} must be a non-empty plain string")
        for field_name in _PLAIN_INTEGER_FIELDS:
            if type(getattr(self, field_name)) is not int:
                raise ValueError(f"{field_name} must be a plain integer")
        if self.sample_fold not in OOF_SUPPORTED_FOLDS:
            raise ValueError("sample_fold must be in supported range 0-4")
        _validate_training_folds(self.training_folds)
        for field_name in _SHA256_FIELDS:
            if not _is_sha256(getattr(self, field_name)):
                raise ValueError(f"{field_name} must be an exact 64-hex SHA-256 fingerprint")
        if self.schema_version != OOF_SCHEMA_VERSION:
            raise ValueError(
                f"schema_version must be {OOF_SCHEMA_VERSION!r}, found {self.schema_version!r}"
            )
        _validate_created_at_utc(self.created_at_utc)
        if self.source_kind != OOF_MODEL_PREDICTION_SOURCE:
            raise ValueError(
                f"source_kind must be {OOF_MODEL_PREDICTION_SOURCE!r}"
            )
        if self.source_task == self.consumer_task:
            raise ValueError("source_task and consumer_task must be distinct")
        if self.task != self.source_task:
            raise ValueError("task must match source_task")

    @classmethod
    def from_dict(cls, value: object) -> "OOFRecord":
        if not isinstance(value, dict):
            raise ValueError("OOF record must be a JSON object")

        expected_keys = {field.name for field in fields(cls)}
        actual_keys = set(value)
        missing = sorted(expected_keys - actual_keys)
        unknown = sorted(actual_keys - expected_keys, key=str)
        if missing or unknown:
            raise ValueError(
                f"OOF record schema mismatch: missing={missing}, unknown={unknown}"
            )
        return cls(**value)


@dataclass(frozen=True)
class OOFAuditReport:
    passed: bool
    records: int
    unique_samples: int
    authoritative_fold_mapping_used: bool
    authoritative_fold_mapping_size: int
    authoritative_fold_matches: int
    errors: list[str]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def load_oof_manifest(path: str | Path) -> list[OOFRecord]:
    manifest_path = Path(path)
    try:
        payload = manifest_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"cannot read OOF manifest {manifest_path}: {exc}") from exc
    try:
        values = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"OOF manifest invalid JSON at line {exc.lineno} column {exc.colno}"
        ) from exc
    if not isinstance(values, list):
        raise ValueError("OOF manifest must be a JSON list")
    records: list[OOFRecord] = []
    for index, value in enumerate(values):
        try:
            records.append(OOFRecord.from_dict(value))
        except ValueError as exc:
            raise ValueError(f"OOF manifest record {index}: {exc}") from exc
    return records


def _resolve_path_with_identity(path_value: object) -> tuple[Path, str]:
    identity = canonical_path_identity(path_value)
    return Path(identity), identity


def _prepare_path_identities(
    values: Iterable[str | Path], kind: str, errors: list[str]
) -> list[str]:
    identities: list[str] = []
    for index, value in enumerate(values):
        try:
            identities.append(canonical_path_identity(str(value)))
        except (OSError, ValueError, TypeError) as exc:
            errors.append(f"invalid {kind} path at index {index}: {exc}")
    return identities


def _is_under_any_root(path_identity: str, root_identities: list[str]) -> bool:
    return any(is_path_within(path_identity, root_identity) for root_identity in root_identities)


def _audit_artifact(
    *,
    record: OOFRecord,
    kind: str,
    path_value: str,
    expected_hash: str,
    errors: list[str],
    allowed_prediction_roots: list[str] | None = None,
    forbidden_source_paths: set[str] | None = None,
) -> Path | None:
    try:
        resolved, path_identity = _resolve_path_with_identity(path_value)
    except (OSError, ValueError, TypeError) as exc:
        errors.append(f"{record.sample_id}: invalid {kind} path: {exc}")
        return None

    if allowed_prediction_roots is not None and not _is_under_any_root(
        path_identity, allowed_prediction_roots
    ):
        errors.append(
            f"{record.sample_id}: {kind} path is outside allowed prediction roots: {path_value}"
        )
    if forbidden_source_paths is not None and path_identity in forbidden_source_paths:
        errors.append(
            f"{record.sample_id}: {kind} path is a forbidden ground-truth source: {path_value}"
        )

    try:
        actual_hash = sha256_path(resolved)
    except FileNotFoundError:
        errors.append(f"{record.sample_id}: missing {kind} path {path_value}")
        return None
    except (OSError, ValueError, TypeError) as exc:
        errors.append(f"{record.sample_id}: cannot hash {kind} path {path_value}: {exc}")
        return None
    if actual_hash.lower() != expected_hash.lower():
        errors.append(f"{record.sample_id}: {kind} checksum mismatch")
    return resolved


def _audit_prediction_metadata(record: OOFRecord, path: Path, errors: list[str]) -> None:
    try:
        payload = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        errors.append(f"{record.sample_id}: cannot read prediction metadata: {exc}")
        return
    try:
        metadata = json.loads(payload)
    except json.JSONDecodeError as exc:
        errors.append(
            f"{record.sample_id}: prediction metadata invalid JSON at line "
            f"{exc.lineno} column {exc.colno}"
        )
        return
    if not isinstance(metadata, dict):
        errors.append(f"{record.sample_id}: prediction metadata must be a JSON object")
        return

    missing = sorted(_METADATA_REQUIRED_FIELDS - set(metadata))
    if missing:
        errors.append(
            f"{record.sample_id}: prediction metadata missing required fields: {missing}"
        )
        return

    inference_run_id = metadata["inference_run_id"]
    if not _is_plain_non_empty_string(inference_run_id):
        errors.append(
            f"{record.sample_id}: prediction metadata inference_run_id must be a non-empty plain string"
        )
    elif inference_run_id != record.inference_run_id:
        errors.append(f"{record.sample_id}: prediction metadata inference_run_id mismatch")

    checkpoint_path = metadata["checkpoint_path"]
    if not _is_plain_non_empty_string(checkpoint_path):
        errors.append(
            f"{record.sample_id}: prediction metadata checkpoint_path must be a non-empty plain string"
        )
    else:
        try:
            metadata_checkpoint = canonical_path_identity(checkpoint_path)
            record_checkpoint = canonical_path_identity(record.checkpoint_path)
        except (OSError, ValueError, TypeError) as exc:
            errors.append(
                f"{record.sample_id}: invalid prediction metadata checkpoint_path: {exc}"
            )
        else:
            if metadata_checkpoint != record_checkpoint:
                errors.append(
                    f"{record.sample_id}: prediction metadata checkpoint_path mismatch"
                )

    for field_name in (
        "checkpoint_sha256",
        "config_sha256",
        "preprocessing_sha256",
    ):
        metadata_value = metadata[field_name]
        if not _is_sha256(metadata_value):
            errors.append(
                f"{record.sample_id}: prediction metadata {field_name} must be an exact 64-hex SHA-256 fingerprint"
            )
        elif metadata_value.lower() != getattr(record, field_name).lower():
            errors.append(f"{record.sample_id}: prediction metadata {field_name} mismatch")

    fold = metadata["fold"]
    if type(fold) is not int:
        errors.append(f"{record.sample_id}: prediction metadata fold must be a plain integer")
    elif fold != record.sample_fold:
        errors.append(f"{record.sample_id}: prediction metadata fold mismatch")

    try:
        metadata_training_folds = _validate_training_folds(
            metadata["training_folds"]
        )
    except ValueError as exc:
        errors.append(f"{record.sample_id}: prediction metadata {exc}")
    else:
        if sorted(metadata_training_folds) != sorted(record.training_folds):
            errors.append(
                f"{record.sample_id}: prediction metadata training_folds mismatch"
            )

    predicted_sample_ids = metadata["predicted_sample_ids"]
    if type(predicted_sample_ids) is not list or any(
        not _is_plain_non_empty_string(item) for item in predicted_sample_ids
    ):
        errors.append(
            f"{record.sample_id}: prediction metadata predicted_sample_ids must be a list of non-empty plain strings"
        )
    elif record.sample_id not in predicted_sample_ids:
        errors.append(
            f"{record.sample_id}: prediction metadata sample_id membership mismatch"
        )


def _prepare_authoritative_sample_folds(
    value: Mapping[str, int] | None, errors: list[str]
) -> tuple[dict[str, int], bool]:
    if value is None:
        errors.append("no authoritative sample fold mapping configured")
        return {}, False
    if not isinstance(value, Mapping):
        errors.append("authoritative sample folds must be a sample_id-to-fold mapping")
        return {}, False
    if not value:
        errors.append("authoritative sample fold mapping must not be empty")
        return {}, False

    error_count = len(errors)
    prepared: dict[str, int] = {}
    for sample_id, fold in value.items():
        if not _is_plain_non_empty_string(sample_id):
            errors.append(
                "authoritative sample fold mapping contains an invalid sample_id"
            )
            continue
        if type(fold) is not int or fold not in OOF_SUPPORTED_FOLDS:
            errors.append(
                f"authoritative fold for {sample_id!r} must be a plain integer "
                "in supported range 0-4"
            )
            continue
        prepared[sample_id] = fold
    return prepared, len(errors) == error_count and bool(prepared)


def audit_oof_records(
    records: list[OOFRecord],
    authoritative_sample_folds: Mapping[str, int] | None = None,
    *,
    allowed_prediction_roots: Iterable[str | Path] | None = None,
    forbidden_source_paths: Iterable[str | Path] | None = None,
) -> OOFAuditReport:
    errors: list[str] = []
    authoritative_folds, authoritative_mapping_used = (
        _prepare_authoritative_sample_folds(authoritative_sample_folds, errors)
    )
    if allowed_prediction_roots is None:
        errors.append("no allowed prediction roots configured")
        allowed_roots: list[str] = []
    else:
        allowed_roots = _prepare_path_identities(
            allowed_prediction_roots, "allowed prediction root", errors
        )
        if not allowed_roots:
            errors.append("no valid allowed prediction roots configured")
    forbidden_paths = set(
        _prepare_path_identities(
            [] if forbidden_source_paths is None else forbidden_source_paths,
            "forbidden source",
            errors,
        )
    )

    seen: set[str] = set()
    authoritative_fold_matches = 0
    for record in records:
        if record.sample_id in seen:
            errors.append(f"duplicate sample_id: {record.sample_id}")
        seen.add(record.sample_id)
        authoritative_fold = authoritative_folds.get(record.sample_id)
        if authoritative_fold is not None:
            if record.sample_fold != authoritative_fold:
                errors.append(
                    f"{record.sample_id}: sample_fold {record.sample_fold} does not "
                    f"match authoritative fold {authoritative_fold}"
                )
            else:
                authoritative_fold_matches += 1
            try:
                validate_oof_exclusion(
                    authoritative_fold,
                    record.training_folds,
                )
            except ProtocolError as exc:
                errors.append(f"{record.sample_id}: {exc}")

        _audit_artifact(
            record=record,
            kind="checkpoint",
            path_value=record.checkpoint_path,
            expected_hash=record.checkpoint_sha256,
            errors=errors,
        )
        _audit_artifact(
            record=record,
            kind="prediction",
            path_value=record.prediction_path,
            expected_hash=record.prediction_sha256,
            errors=errors,
            allowed_prediction_roots=allowed_roots,
            forbidden_source_paths=forbidden_paths,
        )
        metadata_path = _audit_artifact(
            record=record,
            kind="prediction metadata",
            path_value=record.prediction_metadata_path,
            expected_hash=record.prediction_metadata_sha256,
            errors=errors,
            allowed_prediction_roots=allowed_roots,
            forbidden_source_paths=forbidden_paths,
        )
        if metadata_path is not None:
            _audit_prediction_metadata(record, metadata_path, errors)

    expected = set(authoritative_folds)
    missing = sorted(expected - seen)
    unexpected = sorted(seen - expected)
    if missing:
        errors.append(f"missing sample IDs: {missing}")
    if unexpected:
        errors.append(f"unexpected sample IDs: {unexpected}")
    return OOFAuditReport(
        passed=not errors,
        records=len(records),
        unique_samples=len(seen),
        authoritative_fold_mapping_used=authoritative_mapping_used,
        authoritative_fold_mapping_size=len(authoritative_folds),
        authoritative_fold_matches=authoritative_fold_matches,
        errors=errors,
    )
