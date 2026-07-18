"""Strict versioned end-to-end experiment provenance ledger."""

from __future__ import annotations

import csv
import errno
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import shutil
import struct
import sys
import tempfile
import time
import uuid
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping

import torch
import numpy as np
from PIL import Image

if os.name == "nt":
    import msvcrt
else:  # pragma: no cover - exercised on POSIX CI/platforms.
    import fcntl

from puma_research.provenance import (
    LEDGER_COLUMNS,
    ExperimentRecord,
    canonical_sha256,
    sha256_path,
)
from puma_research.path_identity import is_path_within, path_lock_order_key, same_path
from puma_research.protocol_registry import (
    PROTOCOL_VERSION,
    SUPPORTED_PROTOCOL_IDENTITIES,
    get_evaluator_spec,
    split_id_for_fold,
)
from puma_research.labels import TISSUE_ID_TO_NAME


LEDGER_V2_SCHEMA = "puma_experiment_ledger_v2"
PATH_MANIFEST_SCHEMA = "puma_path_manifest_v1"
TENSOR_STATE_HASH_SCHEMA = "puma_tensor_state_v1"
RECORD_TYPES = {"training", "evaluation"}
STATUSES = {"completed", "failed"}
DETERMINISM_STATUSES = {"strict", "best_effort", "disabled"}
ACCOUNTING_PENDING_SCHEMA = "puma_dual_ledger_accounting_pending_v2"
BOUND_PROTOCOL_REPORT_SCHEMA = "puma_bound_protocol_report_v2"
BOUND_PROTOCOL_REPORT_V3_SCHEMA = "puma_bound_protocol_report_v3"
BOUND_PROTOCOL_SAMPLE_IDS_SCHEMA = "puma_bound_protocol_sample_ids_v1"
HISTORICAL_EVALUATOR_IDENTITIES = {
    "puma_protocol_v1": {
        (
            "puma_protocol_v1:tissue_evaluator_v1",
            "puma_tissue_micro_v1",
            "tissue_micro",
        )
    }
}
BOUND_PROTOCOL_REPORT_FIELDS = {
    "schema_version",
    "protocol_version",
    "score_scope",
    "split_id",
    "base_prediction_id",
    "fold",
    "samples",
    "sample_ids",
    "sample_ids_sha256",
    "original_report_path",
    "original_report_sha256",
    "predictions_path",
    "predictions_sha256",
    "evaluator_revision",
    "metric_schema_version",
    "metrics",
}
BOUND_PROTOCOL_REPORT_V3_FIELDS = {
    "schema_version",
    "task",
    "track",
    "protocol_version",
    "score_scope",
    "split_id",
    "fold",
    "aggregation_method",
    "base_prediction_id",
    "evaluator_revision",
    "evaluator_source_sha256",
    "metric_schema_version",
    "label_schema_version",
    "samples",
    "sample_ids",
    "sample_ids_sha256",
    "upstream_training",
    "checkpoint",
    "predictions",
    "original_report",
    "metric_payload",
}
_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,254}$")
_SHA_PATTERN = re.compile(r"^[0-9a-f]{64}$")

LEDGER_V2_COLUMNS = [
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


class AccountingPendingError(TimeoutError):
    """Terminal artifacts are durable but paired ledger publication is pending."""


class _LedgerLockTimeoutError(TimeoutError):
    """A specific ledger lock could not be acquired before its deadline."""


def raw_sha256_file(path: str | Path) -> str:
    """Return the conventional byte-only SHA-256 of one file."""

    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def hash_tensor_state(state: Mapping[str, torch.Tensor]) -> str:
    """Hash a tensor mapping including names, dtypes, shapes, and exact bytes."""

    if not isinstance(state, Mapping) or not state:
        raise ValueError("tensor state must be a non-empty mapping")
    digest = hashlib.sha256()
    digest.update(TENSOR_STATE_HASH_SCHEMA.encode("ascii") + b"\0")
    for name in sorted(state):
        tensor = state[name]
        if not isinstance(name, str) or not name or not isinstance(tensor, torch.Tensor):
            raise TypeError("tensor state entries require non-empty string names and tensors")
        value = tensor.detach().cpu().contiguous()
        metadata = json.dumps(
            {"dtype": str(value.dtype), "name": name, "shape": list(value.shape)},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        raw = value.reshape(-1).view(torch.uint8).numpy().tobytes(order="C")
        digest.update(struct.pack(">Q", len(metadata)))
        digest.update(metadata)
        digest.update(struct.pack(">Q", len(raw)))
        digest.update(raw)
    return digest.hexdigest()


def build_path_manifest(
    paths: Mapping[str, str | Path],
) -> tuple[dict[str, object], str]:
    """Build a sorted, verifiable logical-path to artifact-hash manifest."""

    if not isinstance(paths, Mapping) or not paths:
        raise ValueError("path manifest requires at least one path")
    entries: list[dict[str, str]] = []
    for logical_path in sorted(paths):
        if not isinstance(logical_path, str) or not logical_path:
            raise ValueError("manifest logical paths must be non-empty strings")
        path = Path(paths[logical_path]).resolve()
        entries.append(
            {
                "logical_path": logical_path.replace("\\", "/"),
                "path": str(path),
                "sha256": sha256_path(path),
            }
        )
    manifest: dict[str, object] = {
        "schema_version": PATH_MANIFEST_SCHEMA,
        "entries": entries,
    }
    return manifest, canonical_sha256(manifest)


def snapshot_path_manifest(
    paths: Mapping[str, str | Path], snapshot_root: str | Path
) -> tuple[dict[str, object], str]:
    """Copy inputs into an immutable content-addressed store and manifest it."""

    if not isinstance(paths, Mapping) or not paths:
        raise ValueError("path manifest requires at least one path")
    root = Path(snapshot_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    snapshots: dict[str, Path] = {}
    for logical_path in sorted(paths):
        if not isinstance(logical_path, str) or not logical_path:
            raise ValueError("manifest logical paths must be non-empty strings")
        source = Path(paths[logical_path]).resolve()
        if not source.is_file() and not source.is_dir():
            raise ValueError(f"snapshot source is not a file or directory: {source}")
        source_sha = sha256_path(source)
        object_dir = root / "objects" / source_sha
        target = object_dir / source.name
        object_dir.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if sha256_path(target) != source_sha:
                raise ValueError(f"immutable snapshot hash mismatch: {target}")
        else:
            temporary = object_dir / (
                f".{source.name}.{os.getpid()}.{time.time_ns()}.tmp"
            )
            try:
                if source.is_file():
                    shutil.copy2(source, temporary)
                else:
                    shutil.copytree(source, temporary)
                try:
                    temporary.replace(target)
                except FileExistsError:
                    if sha256_path(target) != source_sha:
                        raise ValueError(f"immutable snapshot collision: {target}")
            finally:
                if temporary.is_file():
                    temporary.unlink()
                elif temporary.is_dir():
                    shutil.rmtree(temporary)
        if sha256_path(target) != source_sha:
            raise ValueError(f"immutable snapshot copy mismatch: {logical_path}")
        snapshots[logical_path] = target
    return build_path_manifest(snapshots)


def capture_environment() -> tuple[dict[str, object], str]:
    """Capture the canonical execution environment required by ledger v2."""

    packages: dict[str, str] = {}
    for name in (
        "numpy",
        "pandas",
        "Pillow",
        "PyYAML",
        "segmentation-models-pytorch",
        "timm",
        "huggingface-hub",
        "safetensors",
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "not-installed"
    environment: dict[str, object] = {
        "python": {
            "implementation": platform.python_implementation(),
            "version": platform.python_version(),
            "executable": str(Path(sys.executable).resolve()),
        },
        "os": {
            "name": os.name,
            "platform": platform.platform(),
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
        },
        "pytorch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "packages": packages,
        "gpu": (
            torch.cuda.get_device_name(torch.cuda.current_device())
            if torch.cuda.is_available()
            else "cpu"
        ),
    }
    return environment, canonical_sha256(environment)


@dataclass(frozen=True)
class ExperimentRecordV2:
    schema_version: str
    record_id: str
    record_type: str
    run_id: str
    parent_run_id: str
    upstream_record_id: str
    status: str
    timestamp_utc: str
    task: str
    track: int
    model: str
    encoder: str
    initialization: str
    initialization_source_identity: str
    initialization_state_scope: str
    initialization_tensor_sha256: str
    initialization_source_path: str
    initialization_source_sha256: str
    seed: int
    fold: int
    split_id: str
    score_scope: str
    aggregation_method: str
    base_prediction_id: str
    evaluator_revision: str
    metric_schema_version: str
    config_path: str
    config_sha256: str
    effective_config_path: str
    effective_config_sha256: str
    effective_config: dict[str, object]
    checkpoint_path: str
    checkpoint_sha256: str
    predictions_path: str
    predictions_sha256: str
    run_summary_path: str
    run_summary_sha256: str
    protocol_report_path: str
    protocol_report_sha256: str
    gate_path: str
    gate_sha256: str
    code_fingerprint: str
    code_manifest: dict[str, object]
    workspace_fingerprint: str
    workspace_manifest: dict[str, object]
    environment_fingerprint: str
    environment: dict[str, object]
    determinism_status: str
    nondeterminism_warnings: list[str]
    runtime_seconds: float
    peak_cuda_allocated_mb: float
    peak_cuda_reserved_mb: float
    gpu_name: str
    primary_metric: str
    primary_score: float | None
    per_class_metrics: dict[str, object]
    failure_reason: str

    def to_row(self) -> dict[str, object]:
        raw = asdict(self)
        for field, json_field in (
            ("effective_config", "effective_config_json"),
            ("code_manifest", "code_manifest_json"),
            ("workspace_manifest", "workspace_manifest_json"),
            ("environment", "environment_json"),
            ("nondeterminism_warnings", "nondeterminism_warnings_json"),
            ("per_class_metrics", "per_class_metrics_json"),
        ):
            raw[json_field] = json.dumps(
                raw.pop(field), sort_keys=True, separators=(",", ":"), ensure_ascii=False
            )
        if raw["primary_score"] is None:
            raw["primary_score"] = ""
        missing = [name for name in LEDGER_V2_COLUMNS if name not in raw]
        extra = [name for name in raw if name not in LEDGER_V2_COLUMNS]
        if missing or extra:
            raise ValueError(f"v2 record schema mismatch: missing={missing}, extra={extra}")
        return {name: raw[name] for name in LEDGER_V2_COLUMNS}

    @classmethod
    def from_row(cls, row: Mapping[str, str]) -> "ExperimentRecordV2":
        if list(row) != LEDGER_V2_COLUMNS:
            raise ValueError("v2 record schema mismatch")
        values: dict[str, object] = dict(row)
        for field in ("track", "seed", "fold"):
            value = row[field]
            try:
                parsed = int(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"invalid integer field {field}") from exc
            if str(parsed) != value:
                raise ValueError(f"invalid integer field {field}")
            values[field] = parsed
        for field in (
            "runtime_seconds",
            "peak_cuda_allocated_mb",
            "peak_cuda_reserved_mb",
        ):
            try:
                values[field] = float(row[field])
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"invalid numeric field {field}") from exc
        values["primary_score"] = None if row["primary_score"] == "" else float(
            row["primary_score"]
        )
        for json_field, field, expected_type in (
            ("effective_config_json", "effective_config", dict),
            ("code_manifest_json", "code_manifest", dict),
            ("workspace_manifest_json", "workspace_manifest", dict),
            ("environment_json", "environment", dict),
            ("nondeterminism_warnings_json", "nondeterminism_warnings", list),
            ("per_class_metrics_json", "per_class_metrics", dict),
        ):
            try:
                parsed = json.loads(row[json_field])
            except (TypeError, json.JSONDecodeError) as exc:
                raise ValueError(f"invalid JSON field {json_field}") from exc
            if not isinstance(parsed, expected_type):
                raise ValueError(f"invalid JSON type for {json_field}")
            values[field] = parsed
            del values[json_field]
        return cls(**values)  # type: ignore[arg-type]


def _require_non_empty(value: object, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")


def _validate_sha(value: str, field: str, *, optional: bool = False) -> None:
    if optional and value == "":
        return
    if not isinstance(value, str) or _SHA_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{field} must be a lowercase SHA-256")


def _validate_finite(value: object, field: str, *, optional: bool = False) -> None:
    if optional and value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite number")
    if not math.isfinite(float(value)):
        raise ValueError(f"{field} must be finite")


def _validate_finite_tree(value: object, field: str) -> None:
    if isinstance(value, bool) or value is None or isinstance(value, (str, int)):
        return
    if isinstance(value, float):
        _validate_finite(value, field)
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_finite_tree(item, f"{field}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{field} keys must be strings")
            _validate_finite_tree(item, f"{field}.{key}")
        return
    raise ValueError(f"{field} is not canonical JSON")


def _validate_path_hash(
    path_text: str,
    sha256: str,
    label: str,
    *,
    required: bool,
) -> None:
    if not path_text and not sha256:
        if required:
            raise ValueError(f"{label} path and hash are required")
        return
    if not path_text or not sha256:
        raise ValueError(f"{label} path/hash pair is incomplete")
    _validate_sha(sha256, f"{label}_sha256")
    path = Path(path_text)
    if not path.exists():
        raise ValueError(f"{label} path does not exist: {path}")
    if sha256_path(path) != sha256:
        raise ValueError(f"{label} hash mismatch")


def _validate_manifest(manifest: object, fingerprint: str, label: str) -> None:
    if not isinstance(manifest, dict) or set(manifest) != {"schema_version", "entries"}:
        raise ValueError(f"{label} manifest schema mismatch")
    if manifest["schema_version"] != PATH_MANIFEST_SCHEMA:
        raise ValueError(f"{label} manifest version mismatch")
    entries = manifest["entries"]
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{label} manifest entries must be a non-empty list")
    logical_paths: list[str] = []
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"logical_path", "path", "sha256"}:
            raise ValueError(f"{label} manifest entry schema mismatch")
        logical = entry["logical_path"]
        path = entry["path"]
        sha = entry["sha256"]
        _require_non_empty(logical, f"{label}.logical_path")
        _require_non_empty(path, f"{label}.path")
        _validate_sha(sha, f"{label}.sha256")
        logical_paths.append(logical)
        if not Path(path).exists() or sha256_path(path) != sha:
            raise ValueError(f"{label} manifest path/hash mismatch for {logical}")
    if logical_paths != sorted(logical_paths) or len(set(logical_paths)) != len(logical_paths):
        raise ValueError(f"{label} manifest logical paths must be sorted and unique")
    _validate_sha(fingerprint, f"{label}_fingerprint")
    if canonical_sha256(manifest) != fingerprint:
        raise ValueError(f"{label} fingerprint mismatch")


def _same_path(left: str | Path, right: str | Path) -> bool:
    return same_path(left, right)


def _load_json_object(path: str | Path, label: str) -> dict[str, object]:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"{label} is invalid JSON") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _manifest_entry_path(
    manifest: dict[str, object], logical_path: str, label: str
) -> Path:
    entries = manifest.get("entries")
    if not isinstance(entries, list):
        raise ValueError(f"{label} manifest entries are invalid")
    matches = [
        entry
        for entry in entries
        if isinstance(entry, dict) and entry.get("logical_path") == logical_path
    ]
    if len(matches) != 1 or not isinstance(matches[0].get("path"), str):
        raise ValueError(f"{label} manifest requires exactly one {logical_path} entry")
    return Path(str(matches[0]["path"]))


def _validate_upstream_identity(
    record: ExperimentRecordV2, training: ExperimentRecordV2
) -> None:
    if record.parent_run_id != training.parent_run_id:
        raise ValueError("evaluation upstream parent identity mismatch")
    identity_fields = (
        "task",
        "track",
        "model",
        "encoder",
        "initialization",
        "initialization_source_identity",
        "initialization_state_scope",
        "initialization_tensor_sha256",
        "initialization_source_sha256",
        "seed",
        "fold",
        "score_scope",
        "aggregation_method",
    )
    for field in identity_fields:
        if getattr(record, field) != getattr(training, field):
            raise ValueError(f"evaluation upstream {field} identity mismatch")
    if (
        record.config_sha256 != training.config_sha256
        or not _same_path(record.config_path, training.config_path)
        or record.effective_config_sha256 != training.effective_config_sha256
        or record.effective_config != training.effective_config
    ):
        raise ValueError("evaluation upstream config identity mismatch")
    if (
        record.workspace_fingerprint != training.workspace_fingerprint
        or record.workspace_manifest != training.workspace_manifest
    ):
        raise ValueError("evaluation upstream workspace identity mismatch")
    if (
        record.run_summary_sha256 != training.run_summary_sha256
        or not _same_path(record.run_summary_path, training.run_summary_path)
    ):
        raise ValueError("evaluation upstream run_summary identity mismatch")


def validate_declared_training_checkpoint(
    training: ExperimentRecordV2,
    checkpoint_path: str | Path,
    checkpoint_sha256: str,
) -> None:
    """Validate a ledger checkpoint or an immutable run-summary selection."""

    checkpoint = Path(checkpoint_path).resolve(strict=False)
    if not checkpoint.is_file() or sha256_path(checkpoint) != checkpoint_sha256:
        raise ValueError("checkpoint path/hash mismatch")
    if _same_path(checkpoint, training.checkpoint_path):
        if checkpoint_sha256 != training.checkpoint_sha256:
            raise ValueError("checkpoint hash does not match completed training record")
        return
    summary_path = Path(training.run_summary_path)
    if not summary_path.is_file() or sha256_path(summary_path) != training.run_summary_sha256:
        raise ValueError("completed training run summary identity mismatch")
    summary = _load_json_object(training.run_summary_path, "upstream run summary")
    expected_summary = {
        "run_id": training.run_id,
        "status": "completed",
        "task": training.task,
        "track": training.track,
        "model_name": training.model,
        "encoder_name": training.encoder,
        "seed": training.seed,
        "fold": training.fold,
        "score_scope": training.score_scope,
        "aggregation_method": training.aggregation_method,
        "config_sha256": training.effective_config_sha256,
    }
    for field, expected in expected_summary.items():
        if summary.get(field) != expected:
            raise ValueError(f"upstream run summary {field} identity mismatch")
    artifacts = summary.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError("upstream run summary artifacts are missing")
    checkpoint_evidence = [
        artifacts.get(name) for name in ("checkpoint", "best_checkpoint")
    ]
    if not any(
        isinstance(item, dict)
        and _same_path(str(item.get("path", "")), checkpoint)
        and item.get("sha256") == checkpoint_sha256
        for item in checkpoint_evidence
    ):
        raise ValueError("checkpoint is not declared by completed training summary")


def _validate_upstream_checkpoint(
    record: ExperimentRecordV2, training: ExperimentRecordV2
) -> None:
    try:
        validate_declared_training_checkpoint(
            training, record.checkpoint_path, record.checkpoint_sha256
        )
    except ValueError as exc:
        raise ValueError("evaluation upstream checkpoint provenance mismatch") from exc


def _expected_validation_sample_ids(training: ExperimentRecordV2) -> list[str]:
    logical_manifest = "folds" if training.task == "nuclei" else "tissue_manifest"
    manifest_label = "folds" if training.task == "nuclei" else "tissue"
    manifest_path = _manifest_entry_path(
        training.workspace_manifest, logical_manifest, "workspace"
    )
    try:
        with manifest_path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            fieldnames = reader.fieldnames or []
    except Exception as exc:
        raise ValueError(f"workspace {manifest_label} manifest is invalid") from exc
    if not rows or "sample_id" not in fieldnames:
        raise ValueError(f"workspace {manifest_label} manifest schema mismatch")

    tissue_ids: list[str] = []
    for row in rows:
        sample_id = row.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id.strip():
            raise ValueError(
                f"workspace {manifest_label} manifest sample_id is invalid"
            )
        tissue_ids.append(sample_id.strip())
    if len(set(tissue_ids)) != len(tissue_ids):
        raise ValueError(f"duplicate {manifest_label} manifest sample_id")

    def parse_fold(value: object) -> int:
        text = value.strip() if isinstance(value, str) else ""
        try:
            parsed = int(text)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("malformed fold value") from exc
        if parsed < 0 or text != str(parsed):
            raise ValueError("malformed fold value")
        return parsed

    if "fold" in fieldnames:
        sample_ids = [
            sample_id
            for sample_id, row in zip(tissue_ids, rows, strict=True)
            if parse_fold(row.get("fold")) == training.fold
        ]
    else:
        folds_path = _manifest_entry_path(
            training.workspace_manifest, "folds", "workspace"
        )
        try:
            with folds_path.open(newline="", encoding="utf-8-sig") as handle:
                folds_reader = csv.DictReader(handle)
                fold_rows = list(folds_reader)
                fold_fieldnames = folds_reader.fieldnames or []
        except Exception as exc:
            raise ValueError("workspace folds manifest is invalid") from exc
        if (
            not fold_rows
            or "sample_id" not in fold_fieldnames
            or "fold" not in fold_fieldnames
        ):
            raise ValueError("workspace folds manifest schema mismatch")
        assignments: dict[str, int] = {}
        for row in fold_rows:
            sample_id = row.get("sample_id")
            if not isinstance(sample_id, str) or not sample_id.strip():
                raise ValueError("workspace folds manifest sample_id is invalid")
            sample_id = sample_id.strip()
            fold = parse_fold(row.get("fold"))
            if sample_id in assignments:
                if assignments[sample_id] != fold:
                    raise ValueError("conflicting fold assignments")
                raise ValueError("duplicate fold assignments")
            assignments[sample_id] = fold
        missing = set(tissue_ids) - assignments.keys()
        if missing:
            raise ValueError("missing fold assignments")
        extra = assignments.keys() - set(tissue_ids)
        if extra:
            raise ValueError("extra fold assignments")
        sample_ids = [
            sample_id
            for sample_id in tissue_ids
            if assignments[sample_id] == training.fold
        ]
    if not sample_ids or len(set(sample_ids)) != len(sample_ids):
        raise ValueError("expected validation sample identity is empty or duplicated")
    return sorted(sample_ids)


def expected_validation_sample_ids(training: ExperimentRecordV2) -> list[str]:
    """Return the exact sorted validation identities bound to a training fold."""

    return _expected_validation_sample_ids(training)


def bound_protocol_sample_ids_sha256(sample_ids: list[str]) -> str:
    """Hash a protocol sample identity set with an explicit version domain."""

    return canonical_sha256(
        {
            "schema_version": BOUND_PROTOCOL_SAMPLE_IDS_SCHEMA,
            "sample_ids": sample_ids,
        }
    )


def _validated_protocol_sample_ids(sample_ids: object) -> list[str]:
    if (
        not isinstance(sample_ids, list)
        or not sample_ids
        or any(not isinstance(item, str) or not item for item in sample_ids)
        or sample_ids != sorted(set(sample_ids))
    ):
        raise ValueError(
            "bound protocol report sample identities must be sorted and unique"
        )
    return sample_ids


def build_bound_protocol_report(
    *,
    original_report_path: str | Path,
    predictions_path: str | Path,
    sample_ids: list[str],
    evaluator_revision: str,
    metric_schema_version: str,
) -> dict[str, object]:
    """Build a v2 report binding exact samples and all evaluation artifacts."""

    expected = _validated_protocol_sample_ids(sample_ids)
    original_path = Path(original_report_path).resolve()
    predictions = Path(predictions_path).resolve()
    if not original_path.is_file() or not predictions.is_dir():
        raise ValueError("original protocol report and predictions directory must exist")
    original = _load_json_object(original_path, "original protocol report")
    metrics = original.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError("original protocol report metrics must be an object")
    protocol_version = str(original.get("protocol_version", ""))
    supported = SUPPORTED_PROTOCOL_IDENTITIES.get(protocol_version)
    if supported is None:
        raise ValueError("unsupported original protocol report identity")
    if (
        evaluator_revision != supported["evaluator_revision"]
        or metric_schema_version != supported["metric_schema_version"]
    ):
        raise ValueError("unsupported evaluator/schema identity")
    samples = original.get("samples")
    if isinstance(samples, bool) or not isinstance(samples, int) or samples != len(expected):
        raise ValueError("original protocol report sample cardinality mismatch")
    metadata = _load_json_object(
        predictions / "prediction_metadata.json", "predictions metadata"
    )
    if metadata.get("predicted_sample_ids") != expected:
        raise ValueError("prediction metadata sample identity mismatch")
    suffix = "_tissue_mask.tif"
    output_ids = sorted(
        path.name[: -len(suffix)]
        for path in predictions.glob(f"*{suffix}")
        if path.is_file()
    )
    if output_ids != expected:
        raise ValueError("prediction output sample identity mismatch")
    return {
        "schema_version": BOUND_PROTOCOL_REPORT_SCHEMA,
        "protocol_version": protocol_version,
        "score_scope": original.get("score_scope"),
        "split_id": original.get("split_id"),
        "base_prediction_id": original.get("base_prediction_id"),
        "fold": original.get("fold"),
        "samples": len(expected),
        "sample_ids": expected,
        "sample_ids_sha256": bound_protocol_sample_ids_sha256(expected),
        "original_report_path": str(original_path),
        "original_report_sha256": sha256_path(original_path),
        "predictions_path": str(predictions),
        "predictions_sha256": sha256_path(predictions),
        "evaluator_revision": evaluator_revision,
        "metric_schema_version": metric_schema_version,
        "metrics": metrics,
    }


def _diagnostic_only_marker(value: object) -> str | None:
    if isinstance(value, Mapping):
        for field, forbidden in (
            ("evaluation_only", True),
            ("model_input_allowed", False),
            ("oof_context_manifest_allowed", False),
        ):
            if value.get(field) is forbidden:
                return field
        if "diagnostic_error_by_tissue" in value:
            return "diagnostic_error_by_tissue"
        for child in value.values():
            found = _diagnostic_only_marker(child)
            if found is not None:
                return found
    elif isinstance(value, list):
        for child in value:
            found = _diagnostic_only_marker(child)
            if found is not None:
                return found
    return None


def _prediction_metadata_for_task(
    *,
    task: str,
    track: int,
    predictions: Path,
    expected_sample_ids: list[str],
    checkpoint_path: str | Path,
    checkpoint_sha256: str,
    effective_config_sha256: str,
    fold: int,
) -> tuple[dict[str, object], str, str]:
    metadata_path = predictions / "prediction_metadata.json"
    metadata = _load_json_object(metadata_path, "prediction metadata")
    marker = _diagnostic_only_marker(metadata)
    if marker is not None:
        raise ValueError(f"prediction metadata contains diagnostic-only marker {marker}")
    expected_common = {
        "checkpoint_sha256": checkpoint_sha256,
        "config_sha256": effective_config_sha256,
        "fold": fold,
        "predicted_sample_ids": expected_sample_ids,
    }
    for field, expected in expected_common.items():
        if metadata.get(field) != expected:
            raise ValueError(f"prediction metadata {field} mismatch")
    if not _same_path(str(metadata.get("checkpoint_path", "")), checkpoint_path):
        raise ValueError("prediction metadata checkpoint_path mismatch")

    spec = get_evaluator_spec(task, track=track if task == "nuclei" else None)
    if metadata.get("task") != task:
        raise ValueError("prediction metadata task mismatch")
    if metadata.get("track") != track:
        raise ValueError("prediction metadata track mismatch")
    if metadata.get("class_order") != list(spec.class_order):
        raise ValueError("prediction metadata class order mismatch")
    if metadata.get("producer_schema_version") == "puma_nuclei_composite_checkpoint_v1":
        prediction_code_manifest = metadata.get("prediction_code_manifest")
        prediction_code_fingerprint = metadata.get("prediction_code_fingerprint")
        if not isinstance(prediction_code_fingerprint, str):
            raise ValueError("prediction code fingerprint is invalid")
        _validate_manifest(
            prediction_code_manifest,
            prediction_code_fingerprint,
            "prediction code",
        )
        provenance_root = metadata.get("prediction_provenance_root")
        if not isinstance(provenance_root, str) or not Path(provenance_root).is_dir():
            raise ValueError("prediction provenance root is invalid")
        if is_path_within(provenance_root, predictions):
            raise ValueError("prediction provenance root must be outside predictions")
        assert isinstance(prediction_code_manifest, dict)
        for entry in prediction_code_manifest["entries"]:  # type: ignore[index]
            if not is_path_within(entry["path"], provenance_root):
                raise ValueError("prediction code snapshot is outside provenance root")
        content_identity = {
            "schema_version": "puma_prediction_code_identity_v1",
            "entries": [
                {
                    "logical_path": entry["logical_path"],
                    "sha256": entry["sha256"],
                }
                for entry in prediction_code_manifest["entries"]  # type: ignore[index]
            ],
        }
        if metadata.get("prediction_code_content_sha256") != canonical_sha256(
            content_identity
        ):
            raise ValueError("prediction code content hash mismatch")
    if task == "tissue":
        schema = "puma_tissue_prediction_v1"
        content_type = "tissue_mask_directory"
        suffix = "_tissue_mask.tif"
        expected_names = {f"{sample_id}{suffix}" for sample_id in expected_sample_ids}
        actual_files = {
            path.name for path in predictions.iterdir() if path.is_file()
        }
        if actual_files != expected_names | {metadata_path.name}:
            raise ValueError("tissue prediction directory contains extra or missing content")
        if any(path.is_dir() for path in predictions.iterdir()):
            raise ValueError("tissue prediction directory contains nested content")
        allowed_labels = set(TISSUE_ID_TO_NAME)
        for sample_id in expected_sample_ids:
            mask_path = predictions / f"{sample_id}{suffix}"
            try:
                with Image.open(mask_path) as image:
                    observed = {int(value) for value in np.unique(np.asarray(image))}
            except Exception as exc:
                raise ValueError(f"invalid tissue prediction mask {mask_path.name}") from exc
            if not observed <= allowed_labels:
                raise ValueError("tissue prediction contains invalid integer label IDs")
    else:
        schema = "puma_nuclei_prediction_v1"
        content_type = "nuclei_multiple_polygons_directory"
        suffix = "_nuclei.json"
        expected_names = {f"{sample_id}{suffix}" for sample_id in expected_sample_ids}
        actual_files = {
            path.name for path in predictions.iterdir() if path.is_file()
        }
        if actual_files != expected_names | {metadata_path.name}:
            raise ValueError("nuclei prediction directory contains extra or missing content")
        if any(path.is_dir() for path in predictions.iterdir()):
            raise ValueError("nuclei prediction directory contains nested content")
        allowed = set(spec.class_order)
        for sample_id in expected_sample_ids:
            payload = _load_json_object(
                predictions / f"{sample_id}{suffix}", "nuclei prediction"
            )
            marker = _diagnostic_only_marker(payload)
            if marker is not None:
                raise ValueError(f"nuclei prediction contains diagnostic-only marker {marker}")
            if payload.get("type") != "Multiple polygons" or not isinstance(
                payload.get("polygons"), list
            ):
                raise ValueError("nuclei prediction content schema mismatch")
            for polygon in payload["polygons"]:  # type: ignore[index]
                if not isinstance(polygon, dict) or polygon.get("name") not in allowed:
                    raise ValueError("nuclei prediction contains wrong track class")
                score = polygon.get("score")
                if (
                    isinstance(score, bool)
                    or not isinstance(score, (int, float))
                    or not math.isfinite(float(score))
                    or not 0.0 <= float(score) <= 1.0
                ):
                    raise ValueError("nuclei prediction contains invalid score")
                points = polygon.get("path_points")
                if not isinstance(points, list) or len(points) < 3:
                    raise ValueError("nuclei prediction polygon points are invalid")
                for point in points:
                    if (
                        not isinstance(point, list)
                        or len(point) < 2
                        or any(
                            isinstance(value, bool)
                            or not isinstance(value, (int, float))
                            or not math.isfinite(float(value))
                            for value in point[:2]
                        )
                    ):
                        raise ValueError("nuclei prediction coordinates are invalid")

    if metadata.get("prediction_schema_version") != schema:
        raise ValueError("prediction metadata schema version mismatch")
    if metadata.get("content_type") != content_type:
        raise ValueError("prediction metadata content type mismatch")
    return metadata, schema, content_type


def _numeric_tree_equal(left: object, right: object) -> bool:
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return set(left) == set(right) and all(
            _numeric_tree_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _numeric_tree_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    if (
        isinstance(left, (int, float))
        and not isinstance(left, bool)
        and isinstance(right, (int, float))
        and not isinstance(right, bool)
    ):
        return math.isfinite(float(left)) and math.isfinite(float(right)) and math.isclose(
            float(left), float(right), rel_tol=1e-12, abs_tol=1e-12
        )
    return left == right


def _validated_tissue_metrics(
    metrics: object, *, class_order: tuple[str, ...]
) -> dict[str, object]:
    if not isinstance(metrics, dict) or metrics.get("aggregation_method") != "tissue_micro":
        raise ValueError("tissue protocol report metrics are missing or malformed")
    per_class = metrics.get("per_class")
    expected_classes = [name for name in class_order if name != "background"]
    if not isinstance(per_class, dict) or set(per_class) != set(expected_classes):
        raise ValueError("tissue metric per-class identity mismatch")
    recomputed: list[float] = []
    for name in expected_classes:
        item = per_class[name]
        if not isinstance(item, dict) or set(item) != {
            "dice",
            "intersection",
            "gt_pixels",
            "pred_pixels",
            "present_in_ground_truth",
        }:
            raise ValueError(f"tissue metric schema mismatch for {name}")
        intersection = item["intersection"]
        gt_pixels = item["gt_pixels"]
        pred_pixels = item["pred_pixels"]
        if any(
            type(value) is not int or value < 0
            for value in (intersection, gt_pixels, pred_pixels)
        ):
            raise ValueError(f"tissue metric counts are invalid for {name}")
        if intersection > min(gt_pixels, pred_pixels):
            raise ValueError(f"tissue metric intersection is invalid for {name}")
        if item["present_in_ground_truth"] is not (gt_pixels > 0):
            raise ValueError(f"tissue metric support flag mismatch for {name}")
        expected_dice = (
            0.0 if intersection == 0 else (2.0 * intersection) / (gt_pixels + pred_pixels)
        )
        observed_dice = item["dice"]
        if (
            isinstance(observed_dice, bool)
            or not isinstance(observed_dice, (int, float))
            or not math.isfinite(float(observed_dice))
            or not math.isclose(
                float(observed_dice), expected_dice, rel_tol=1e-12, abs_tol=1e-12
            )
        ):
            raise ValueError(f"tissue metric dice recomputation mismatch for {name}")
        recomputed.append(expected_dice)
    expected_average = float(np.mean(recomputed))
    observed_average = metrics.get("average_micro_dice")
    if (
        isinstance(observed_average, bool)
        or not isinstance(observed_average, (int, float))
        or not math.isfinite(float(observed_average))
        or not math.isclose(
            float(observed_average), expected_average, rel_tol=1e-12, abs_tol=1e-12
        )
    ):
        raise ValueError("tissue metric average recomputation mismatch")
    return metrics


def _validated_nuclei_metrics(
    original: Mapping[str, object], *, class_order: tuple[str, ...]
) -> dict[str, object]:
    from puma_research.metrics import nuclei_scores_from_counts
    from puma_research.official_metrics import (
        NucleiRoiResult,
        aggregate_nuclei_counts,
        aggregate_official_per_roi,
    )

    samples = original.get("samples")
    sample_ids = original.get("sample_ids")
    per_sample = original.get("per_sample")
    if (
        type(samples) is not int
        or samples <= 0
        or not isinstance(sample_ids, list)
        or len(sample_ids) != samples
        or not isinstance(per_sample, list)
        or len(per_sample) != samples
    ):
        raise ValueError("nuclei per-sample metric evidence is incomplete")
    expected_ids = list(sample_ids)
    results: list[NucleiRoiResult] = []
    observed_ids: list[str] = []
    classes = list(class_order)
    for item in per_sample:
        if not isinstance(item, dict) or set(item) != {
            "sample_id",
            "counts",
            "scores",
            "active_classes",
        }:
            raise ValueError("nuclei per-sample metric schema mismatch")
        sample_id = item["sample_id"]
        counts = item["counts"]
        scores = item["scores"]
        active = item["active_classes"]
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError("nuclei per-sample sample_id is invalid")
        if not isinstance(counts, dict) or set(counts) != set(classes):
            raise ValueError("nuclei per-sample count classes mismatch")
        normalized_counts: dict[str, dict[str, int]] = {}
        for name in classes:
            bucket = counts[name]
            if not isinstance(bucket, dict) or set(bucket) != {"TP", "FP", "FN"}:
                raise ValueError("nuclei per-sample count schema mismatch")
            if any(type(bucket[key]) is not int or bucket[key] < 0 for key in bucket):
                raise ValueError("nuclei per-sample counts must be non-negative integers")
            normalized_counts[name] = {key: int(bucket[key]) for key in ("TP", "FP", "FN")}
        expected_scores = nuclei_scores_from_counts(normalized_counts, classes)
        if not isinstance(scores, dict):
            raise ValueError("nuclei per-sample scores are missing")
        if "macro_all_configured" not in scores:
            expected_scores.pop("macro_all_configured", None)
        if not _numeric_tree_equal(scores, expected_scores):
            raise ValueError("nuclei per-sample score recomputation mismatch")
        expected_active = [
            name
            for name in classes
            if sum(normalized_counts[name].values()) > 0
        ]
        if active != expected_active:
            raise ValueError("nuclei per-sample active-class identity mismatch")
        observed_ids.append(sample_id)
        results.append(
            NucleiRoiResult(
                sample_id=sample_id,
                counts=normalized_counts,
                scores=expected_scores,
                active_classes=tuple(expected_active),
            )
        )
    if sorted(observed_ids) != expected_ids or len(set(observed_ids)) != len(observed_ids):
        raise ValueError("nuclei per-sample identities mismatch")
    expected_official = aggregate_official_per_roi(results, classes)
    expected_aggregate = aggregate_nuclei_counts(results, classes)
    if not _numeric_tree_equal(original.get("official_per_roi"), expected_official):
        raise ValueError("nuclei official headline recomputation mismatch")
    if not _numeric_tree_equal(original.get("aggregate_counts"), expected_aggregate):
        raise ValueError("nuclei aggregate-count recomputation mismatch")
    return {
        "official_per_roi": original["official_per_roi"],
        "aggregate_counts": original["aggregate_counts"],
        "per_sample": per_sample,
    }


def _metric_payload_for_task(
    original: Mapping[str, object], *, task: str, track: int
) -> dict[str, object]:
    spec = get_evaluator_spec(task, track=track if task == "nuclei" else None)
    expected_identity = {
        "protocol_version": PROTOCOL_VERSION,
        "split_id": split_id_for_fold(original.get("fold")),
        "aggregation_method": spec.aggregation_method.value,
        "evaluator_revision": spec.evaluator_revision,
        "metric_schema_version": spec.metric_schema_version,
        "label_schema_version": spec.label_schema_version,
    }
    for field, expected in expected_identity.items():
        if original.get(field) != expected:
            raise ValueError(f"protocol report {field} identity mismatch")
    if original.get("class_order") != list(spec.class_order):
        raise ValueError("protocol report class order mismatch")
    if original.get("task") != task:
        raise ValueError("protocol report task identity mismatch")
    if original.get("track") != track:
        raise ValueError("protocol report track identity mismatch")
    if task == "tissue":
        metrics = _validated_tissue_metrics(
            original.get("metrics"), class_order=spec.class_order
        )
        return {"metrics": metrics}

    if original.get("exact_reference_trace_checked") is not False:
        raise ValueError("nuclei production report must not claim exact reference replay")
    coverage = original.get("exact_reference_coverage")
    from puma_research.official_evaluator_adapter import load_exact_reference_coverage

    expected_coverage = dict(load_exact_reference_coverage(Path(__file__).resolve().parents[2], track))
    if coverage != expected_coverage:
        raise ValueError("nuclei protocol report fixture-v3 coverage mismatch")
    recomputed = _validated_nuclei_metrics(original, class_order=spec.class_order)
    diagnostic = original.get("diagnostic_error_by_tissue")
    expected_flags = {
        "schema_version": "puma_diagnostic_error_by_tissue_v1",
        "evaluation_only": True,
        "model_input_allowed": False,
        "oof_context_manifest_allowed": False,
    }
    if not isinstance(diagnostic, dict) or any(
        diagnostic.get(field) != value for field, value in expected_flags.items()
    ):
        raise ValueError("nuclei diagnostic leakage flags mismatch")
    return {
        "official_per_roi": recomputed["official_per_roi"],
        "aggregate_counts": recomputed["aggregate_counts"],
        "diagnostic_error_by_tissue": diagnostic,
        "per_sample": recomputed["per_sample"],
        "confusion_matrix": original.get("confusion_matrix"),
    }


def build_bound_protocol_report_v3(
    *,
    ledger_path: str | Path,
    training: ExperimentRecordV2,
    original_report_path: str | Path,
    predictions_path: str | Path,
    checkpoint_path: str | Path,
) -> dict[str, object]:
    """Build a task-dispatched report binding the complete producer lineage."""

    ledger = Path(ledger_path).resolve(strict=False)
    original_path = Path(original_report_path).resolve(strict=False)
    predictions = Path(predictions_path).resolve(strict=False)
    checkpoint = Path(checkpoint_path).resolve(strict=False)
    if not ledger.is_file() or not original_path.is_file() or not predictions.is_dir():
        raise ValueError("ledger, original report, and predictions must exist")
    checkpoint_sha256 = sha256_path(checkpoint)
    validate_declared_training_checkpoint(training, checkpoint, checkpoint_sha256)
    spec = get_evaluator_spec(
        training.task, track=training.track if training.task == "nuclei" else None
    )
    expected = _expected_validation_sample_ids(training)
    original = _load_json_object(original_path, "original protocol report")
    if original.get("samples") != len(expected) or original.get("sample_ids") != expected:
        raise ValueError("original protocol report sample identity mismatch")
    if original.get("score_scope") != training.score_scope:
        raise ValueError("original protocol report score scope mismatch")
    if original.get("base_prediction_id") != training.run_id:
        raise ValueError("original protocol report upstream run mismatch")
    metric_payload = _metric_payload_for_task(
        original, task=training.task, track=training.track
    )
    metadata, prediction_schema, content_type = _prediction_metadata_for_task(
        task=training.task,
        track=training.track,
        predictions=predictions,
        expected_sample_ids=expected,
        checkpoint_path=checkpoint,
        checkpoint_sha256=checkpoint_sha256,
        effective_config_sha256=training.effective_config_sha256,
        fold=training.fold,
    )
    metadata_path = predictions / "prediction_metadata.json"
    return {
        "schema_version": BOUND_PROTOCOL_REPORT_V3_SCHEMA,
        "task": training.task,
        "track": training.track,
        "protocol_version": PROTOCOL_VERSION,
        "score_scope": training.score_scope,
        "split_id": split_id_for_fold(training.fold),
        "fold": training.fold,
        "aggregation_method": spec.aggregation_method.value,
        "base_prediction_id": training.run_id,
        "evaluator_revision": spec.evaluator_revision,
        "evaluator_source_sha256": spec.source_sha256,
        "metric_schema_version": spec.metric_schema_version,
        "label_schema_version": spec.label_schema_version,
        "samples": len(expected),
        "sample_ids": expected,
        "sample_ids_sha256": bound_protocol_sample_ids_sha256(expected),
        "upstream_training": {
            "ledger_path": str(ledger),
            "ledger_sha256": sha256_path(ledger),
            "record_id": training.record_id,
            "row_sha256": canonical_sha256(training.to_row()),
            "run_id": training.run_id,
            "task": training.task,
            "track": training.track,
            "model": training.model,
            "fold": training.fold,
            "split_id": training.split_id,
            "config_path": training.config_path,
            "config_sha256": training.config_sha256,
            "effective_config_path": training.effective_config_path,
            "effective_config_sha256": training.effective_config_sha256,
            "run_summary_path": training.run_summary_path,
            "run_summary_sha256": training.run_summary_sha256,
        },
        "checkpoint": {"path": str(checkpoint), "sha256": checkpoint_sha256},
        "predictions": {
            "path": str(predictions),
            "sha256": sha256_path(predictions),
            "metadata_path": str(metadata_path),
            "metadata_sha256": sha256_path(metadata_path),
            "schema_version": prediction_schema,
            "content_type": content_type,
        },
        "original_report": {
            "path": str(original_path),
            "sha256": sha256_path(original_path),
        },
        "metric_payload": metric_payload,
    }


def write_bound_protocol_report_exclusive(
    path: str | Path, payload: dict[str, object]
) -> Path:
    """Write one immutable bound protocol report without overwriting evidence."""

    expected_fields = (
        BOUND_PROTOCOL_REPORT_V3_FIELDS
        if payload.get("schema_version") == BOUND_PROTOCOL_REPORT_V3_SCHEMA
        else BOUND_PROTOCOL_REPORT_FIELDS
    )
    if set(payload) != expected_fields:
        raise ValueError("bound protocol report schema mismatch")
    destination = Path(path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    _write_fsynced_bytes(destination, _canonical_json_bytes(payload))
    return destination


def _validate_bound_protocol_report(
    record: ExperimentRecordV2,
    training: ExperimentRecordV2,
    report: dict[str, object],
) -> dict[str, object]:
    if set(report) != BOUND_PROTOCOL_REPORT_FIELDS:
        raise ValueError("bound protocol report schema mismatch")
    if report.get("schema_version") != BOUND_PROTOCOL_REPORT_SCHEMA:
        raise ValueError("bound protocol report version mismatch")
    expected = _expected_validation_sample_ids(training)
    sample_ids = _validated_protocol_sample_ids(report.get("sample_ids"))
    if sample_ids != expected:
        raise ValueError("bound protocol report sample identity mismatch")
    if report.get("sample_ids_sha256") != bound_protocol_sample_ids_sha256(expected):
        raise ValueError("bound protocol report sample identity hash mismatch")
    if report.get("samples") != len(expected):
        raise ValueError("bound protocol report sample cardinality mismatch")
    original_path = report.get("original_report_path")
    original_sha = report.get("original_report_sha256")
    predictions_path = report.get("predictions_path")
    predictions_sha = report.get("predictions_sha256")
    if not isinstance(original_path, str) or not isinstance(original_sha, str):
        raise ValueError("bound original report identity mismatch")
    if not isinstance(predictions_path, str) or not isinstance(predictions_sha, str):
        raise ValueError("bound predictions identity mismatch")
    _validate_path_hash(
        original_path, original_sha, "bound original protocol report", required=True
    )
    if not _same_path(predictions_path, record.predictions_path):
        raise ValueError(
            "prediction artifact sample identity mismatch (bound report path)"
        )
    if predictions_sha != record.predictions_sha256:
        raise ValueError(
            "prediction artifact sample identity mismatch (bound report hash)"
        )
    _validate_path_hash(predictions_path, predictions_sha, "bound predictions", required=True)
    if report.get("evaluator_revision") != record.evaluator_revision:
        raise ValueError("bound protocol report evaluator revision mismatch")
    if report.get("metric_schema_version") != record.metric_schema_version:
        raise ValueError("bound protocol report metric schema version mismatch")
    original = _load_json_object(original_path, "original protocol report")
    for field in (
        "protocol_version",
        "score_scope",
        "split_id",
        "base_prediction_id",
        "fold",
        "samples",
        "metrics",
    ):
        if report.get(field) != original.get(field):
            raise ValueError(f"bound original protocol report {field} mismatch")
    return original


def _validate_bound_protocol_report_v3(
    record: ExperimentRecordV2,
    training: ExperimentRecordV2,
    report: dict[str, object],
) -> tuple[dict[str, object], dict[str, object]]:
    if set(report) != BOUND_PROTOCOL_REPORT_V3_FIELDS:
        raise ValueError("bound protocol report v3 schema mismatch")
    expected_ids = _expected_validation_sample_ids(training)
    if _validated_protocol_sample_ids(report.get("sample_ids")) != expected_ids:
        raise ValueError("bound protocol report v3 sample identity mismatch")
    if report.get("sample_ids_sha256") != bound_protocol_sample_ids_sha256(expected_ids):
        raise ValueError("bound protocol report v3 sample identity hash mismatch")
    spec = get_evaluator_spec(
        training.task, track=training.track if training.task == "nuclei" else None
    )
    expected_identity = {
        "task": training.task,
        "track": training.track,
        "protocol_version": PROTOCOL_VERSION,
        "score_scope": training.score_scope,
        "split_id": split_id_for_fold(training.fold),
        "fold": training.fold,
        "aggregation_method": spec.aggregation_method.value,
        "base_prediction_id": training.run_id,
        "evaluator_revision": spec.evaluator_revision,
        "evaluator_source_sha256": spec.source_sha256,
        "metric_schema_version": spec.metric_schema_version,
        "label_schema_version": spec.label_schema_version,
        "samples": len(expected_ids),
    }
    for field, expected in expected_identity.items():
        if report.get(field) != expected:
            raise ValueError(f"bound protocol report v3 {field} identity mismatch")
    upstream = report.get("upstream_training")
    checkpoint = report.get("checkpoint")
    predictions = report.get("predictions")
    original_ref = report.get("original_report")
    if not all(isinstance(value, dict) for value in (upstream, checkpoint, predictions, original_ref)):
        raise ValueError("bound protocol report v3 lineage is incomplete")
    expected_upstream = {
        "record_id": training.record_id,
        "row_sha256": canonical_sha256(training.to_row()),
        "run_id": training.run_id,
        "task": training.task,
        "track": training.track,
        "model": training.model,
        "fold": training.fold,
        "split_id": training.split_id,
        "config_path": training.config_path,
        "config_sha256": training.config_sha256,
        "effective_config_path": training.effective_config_path,
        "effective_config_sha256": training.effective_config_sha256,
        "run_summary_path": training.run_summary_path,
        "run_summary_sha256": training.run_summary_sha256,
    }
    assert isinstance(upstream, dict)
    for field, expected in expected_upstream.items():
        actual = upstream.get(field)
        if field.endswith("_path"):
            matches = isinstance(actual, str) and _same_path(actual, expected)
        else:
            matches = actual == expected
        if not matches:
            raise ValueError(f"bound protocol report v3 upstream {field} mismatch")
    if not isinstance(upstream.get("ledger_path"), str):
        raise ValueError("bound protocol report v3 upstream ledger path missing")
    _validate_sha(str(upstream.get("ledger_sha256", "")), "upstream ledger sha256")
    assert isinstance(checkpoint, dict)
    if not _same_path(str(checkpoint.get("path", "")), record.checkpoint_path) or checkpoint.get(
        "sha256"
    ) != record.checkpoint_sha256:
        raise ValueError("bound protocol report v3 checkpoint identity mismatch")
    assert isinstance(predictions, dict)
    if not _same_path(str(predictions.get("path", "")), record.predictions_path) or predictions.get(
        "sha256"
    ) != record.predictions_sha256:
        raise ValueError("bound protocol report v3 predictions identity mismatch")
    metadata_path = Path(record.predictions_path) / "prediction_metadata.json"
    if not _same_path(str(predictions.get("metadata_path", "")), metadata_path) or predictions.get(
        "metadata_sha256"
    ) != sha256_path(metadata_path):
        raise ValueError("bound protocol report v3 prediction metadata identity mismatch")
    assert isinstance(original_ref, dict)
    original_path = original_ref.get("path")
    if not isinstance(original_path, str):
        raise ValueError("bound protocol report v3 original report path missing")
    _validate_path_hash(
        original_path,
        str(original_ref.get("sha256", "")),
        "bound original protocol report v3",
        required=True,
    )
    original = _load_json_object(original_path, "original protocol report")
    metric_payload = _metric_payload_for_task(
        original, task=training.task, track=training.track
    )
    if report.get("metric_payload") != metric_payload:
        raise ValueError("bound protocol report v3 metric payload mismatch")
    metadata, schema, content_type = _prediction_metadata_for_task(
        task=training.task,
        track=training.track,
        predictions=Path(record.predictions_path),
        expected_sample_ids=expected_ids,
        checkpoint_path=record.checkpoint_path,
        checkpoint_sha256=record.checkpoint_sha256,
        effective_config_sha256=record.effective_config_sha256,
        fold=record.fold,
    )
    if predictions.get("schema_version") != schema or predictions.get(
        "content_type"
    ) != content_type:
        raise ValueError("bound protocol report v3 prediction content identity mismatch")
    return original, metadata


def _validate_prediction_completeness(
    record: ExperimentRecordV2,
    training: ExperimentRecordV2,
    report: dict[str, object],
    metadata: dict[str, object],
) -> None:
    expected = _expected_validation_sample_ids(training)
    predicted = metadata.get("predicted_sample_ids")
    if (
        not isinstance(predicted, list)
        or any(not isinstance(item, str) or not item for item in predicted)
        or predicted != sorted(set(predicted))
        or predicted != expected
    ):
        raise ValueError("prediction metadata sample identity mismatch")
    suffix = "_tissue_mask.tif"
    actual = sorted(
        path.name[: -len(suffix)]
        for path in Path(record.predictions_path).glob(f"*{suffix}")
        if path.is_file()
    )
    if actual != expected:
        raise ValueError("prediction output sample identity mismatch")
    samples = report.get("samples")
    if isinstance(samples, bool) or not isinstance(samples, int) or samples != len(expected):
        raise ValueError("protocol report sample cardinality mismatch")


def _validate_supported_protocol_identity(
    record: ExperimentRecordV2,
    report: dict[str, object],
    training: ExperimentRecordV2,
    *,
    allow_historical_identity: bool,
) -> None:
    protocol_version = report.get("protocol_version")
    supported = SUPPORTED_PROTOCOL_IDENTITIES.get(str(protocol_version))
    if supported is None:
        raise ValueError("supported protocol identity was not found")
    current_identity = (
        record.evaluator_revision == supported["evaluator_revision"]
        and record.metric_schema_version == supported["metric_schema_version"]
        and record.aggregation_method == supported["aggregation_method"]
    )
    historical_identity = (
        allow_historical_identity
        and (
            record.evaluator_revision,
            record.metric_schema_version,
            record.aggregation_method,
        )
        in HISTORICAL_EVALUATOR_IDENTITIES.get(str(protocol_version), set())
    )
    if not (current_identity or historical_identity):
        raise ValueError("supported evaluator/schema identity mismatch")
    if not historical_identity and (
        record.evaluator_revision != supported["evaluator_revision"]
        or record.metric_schema_version != supported["metric_schema_version"]
    ):
        raise ValueError("supported evaluator/schema identity mismatch")
    if not historical_identity and record.aggregation_method != supported["aggregation_method"]:
        raise ValueError("supported aggregation identity mismatch")
    expected_split = str(supported["split_id_template"]).format(fold=training.fold)
    if record.split_id != expected_split or report.get("split_id") != expected_split:
        raise ValueError("supported split identity mismatch")
    if (
        record.base_prediction_id != training.run_id
        or report.get("base_prediction_id") != training.run_id
    ):
        raise ValueError("upstream prediction identity mismatch")


def validate_experiment_record_v2(
    record: ExperimentRecordV2,
    prior_records: list[ExperimentRecordV2] | None = None,
    *,
    verify_paths: bool = True,
    allow_historical_identity: bool = False,
) -> None:
    """Validate strict schema/types/artifacts and training-to-evaluation lineage."""

    prior_records = prior_records or []
    if record.schema_version != LEDGER_V2_SCHEMA:
        raise ValueError("v2 schema_version mismatch")
    for field in ("record_id", "run_id"):
        value = getattr(record, field)
        if not isinstance(value, str) or _ID_PATTERN.fullmatch(value) is None:
            raise ValueError(f"invalid {field}")
    if record.parent_run_id and _ID_PATTERN.fullmatch(record.parent_run_id) is None:
        raise ValueError("invalid parent_run_id")
    if record.upstream_record_id and _ID_PATTERN.fullmatch(record.upstream_record_id) is None:
        raise ValueError("invalid upstream_record_id")
    if record.record_type not in RECORD_TYPES:
        raise ValueError("invalid record_type")
    if record.status not in STATUSES:
        raise ValueError("invalid status")
    try:
        timestamp = datetime.fromisoformat(record.timestamp_utc)
    except (TypeError, ValueError) as exc:
        raise ValueError("timestamp_utc must be ISO-8601") from exc
    if timestamp.tzinfo is None or timestamp.utcoffset() != timezone.utc.utcoffset(timestamp):
        raise ValueError("timestamp_utc must include UTC timezone")
    for field in (
        "task",
        "model",
        "encoder",
        "initialization",
        "split_id",
        "score_scope",
        "aggregation_method",
        "base_prediction_id",
        "gpu_name",
    ):
        _require_non_empty(getattr(record, field), field)
    for field in ("track", "seed", "fold"):
        if isinstance(getattr(record, field), bool) or not isinstance(getattr(record, field), int):
            raise ValueError(f"{field} must be an integer")
    if record.determinism_status not in DETERMINISM_STATUSES:
        raise ValueError("invalid determinism_status")
    if not isinstance(record.nondeterminism_warnings, list) or any(
        not isinstance(item, str) or not item for item in record.nondeterminism_warnings
    ):
        raise ValueError("nondeterminism_warnings must be a list of non-empty strings")
    for field in (
        "runtime_seconds",
        "peak_cuda_allocated_mb",
        "peak_cuda_reserved_mb",
    ):
        _validate_finite(getattr(record, field), field)
        if float(getattr(record, field)) < 0:
            raise ValueError(f"{field} must be non-negative")
    _validate_finite(record.primary_score, "primary_score", optional=True)
    _validate_finite_tree(record.per_class_metrics, "per_class_metrics")
    _validate_finite_tree(record.effective_config, "effective_config")
    _validate_finite_tree(record.environment, "environment")
    _validate_sha(record.effective_config_sha256, "effective_config_sha256")
    if canonical_sha256(record.effective_config) != record.effective_config_sha256:
        raise ValueError("effective_config hash mismatch")
    required_environment = {"python", "os", "pytorch", "cuda", "cudnn", "packages", "gpu"}
    if not isinstance(record.environment, dict) or not required_environment.issubset(record.environment):
        raise ValueError("environment JSON missing required fields")
    _validate_sha(record.environment_fingerprint, "environment_fingerprint")
    if canonical_sha256(record.environment) != record.environment_fingerprint:
        raise ValueError("environment fingerprint mismatch")
    _validate_sha(
        record.initialization_tensor_sha256,
        "initialization_tensor_sha256",
        optional=record.status == "failed",
    )
    if record.status == "completed":
        _require_non_empty(record.initialization_source_identity, "initialization_source_identity")
        _require_non_empty(record.initialization_state_scope, "initialization_state_scope")
        _require_non_empty(record.primary_metric, "primary_metric")
        if record.primary_score is None:
            raise ValueError("completed record primary_score is required")
        if record.failure_reason:
            raise ValueError("completed record failure_reason must be blank")
    elif not record.failure_reason:
        raise ValueError("failed record failure_reason is required")
    if bool(record.initialization_source_path) != bool(record.initialization_source_sha256):
        raise ValueError("initialization source path/hash pair is incomplete")
    if record.initialization_source_path:
        _validate_sha(record.initialization_source_sha256, "initialization_source_sha256")
        if verify_paths and raw_sha256_file(record.initialization_source_path) != record.initialization_source_sha256:
            raise ValueError("initialization source file hash mismatch")
    if verify_paths:
        _validate_path_hash(record.config_path, record.config_sha256, "config", required=True)
        if record.effective_config_path:
            path = Path(record.effective_config_path)
            if not path.is_file():
                raise ValueError("effective_config path does not exist")
            try:
                stored_effective = json.loads(path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise ValueError("effective_config path is not valid JSON") from exc
            if stored_effective != record.effective_config:
                raise ValueError("effective_config path content mismatch")
        elif record.status == "completed":
            raise ValueError("completed record effective_config path is required")
        _validate_manifest(record.code_manifest, record.code_fingerprint, "code")
        _validate_manifest(record.workspace_manifest, record.workspace_fingerprint, "workspace")
        _validate_path_hash(
            record.checkpoint_path,
            record.checkpoint_sha256,
            "checkpoint",
            required=record.status == "completed",
        )
        _validate_path_hash(
            record.run_summary_path,
            record.run_summary_sha256,
            "run_summary",
            required=record.status == "completed",
        )
        _validate_path_hash(
            record.predictions_path,
            record.predictions_sha256,
            "predictions",
            required=record.record_type == "evaluation" and record.status == "completed",
        )
        _validate_path_hash(
            record.protocol_report_path,
            record.protocol_report_sha256,
            "protocol_report",
            required=record.record_type == "evaluation" and record.status == "completed",
        )
        _validate_path_hash(record.gate_path, record.gate_sha256, "gate", required=False)
    if record.record_type == "training":
        if record.upstream_record_id:
            raise ValueError("training record upstream_record_id must be blank")
        if any(
            (
                record.evaluator_revision,
                record.metric_schema_version,
                record.predictions_path,
                record.predictions_sha256,
                record.protocol_report_path,
                record.protocol_report_sha256,
                record.gate_path,
                record.gate_sha256,
            )
        ):
            raise ValueError("training record contains evaluation-only fields")
        return

    _require_non_empty(record.upstream_record_id, "evaluation upstream_record_id")
    _require_non_empty(record.evaluator_revision, "evaluator_revision")
    _require_non_empty(record.metric_schema_version, "metric_schema_version")
    matches = [item for item in prior_records if item.record_id == record.upstream_record_id]
    if len(matches) != 1:
        raise ValueError("evaluation upstream training record does not exist")
    training = matches[0]
    if training.record_type != "training" or training.status != "completed":
        raise ValueError("evaluation upstream record is not completed training")
    if training.run_id != record.run_id:
        raise ValueError("evaluation run_id does not match upstream training")
    _validate_upstream_identity(record, training)
    if not verify_paths:
        return
    _validate_upstream_checkpoint(record, training)
    report = _load_json_object(record.protocol_report_path, "protocol report")
    if report.get("schema_version") == BOUND_PROTOCOL_REPORT_V3_SCHEMA:
        original, metadata = _validate_bound_protocol_report_v3(
            record, training, report
        )
        spec = get_evaluator_spec(
            record.task, track=record.track if record.task == "nuclei" else None
        )
        if (
            record.evaluator_revision != spec.evaluator_revision
            or record.metric_schema_version != spec.metric_schema_version
            or record.aggregation_method != spec.aggregation_method.value
        ):
            raise ValueError("task-dispatched evaluator/schema identity mismatch")
        metric_payload = report["metric_payload"]
        if record.task == "tissue":
            metrics = metric_payload["metrics"]  # type: ignore[index]
            if metrics.get("average_micro_dice") != record.primary_score:
                raise ValueError("protocol report primary metric mismatch")
            per_class = metrics.get("per_class")
            if not isinstance(per_class, dict):
                raise ValueError("protocol report per-class metrics mismatch")
            observed = {
                name: value.get("dice")
                for name, value in per_class.items()
                if isinstance(value, dict)
            }
            if record.primary_metric != "average_micro_dice" or observed != record.per_class_metrics:
                raise ValueError("protocol report tissue metric identity mismatch")
        elif record.task == "nuclei":
            official = metric_payload["official_per_roi"]  # type: ignore[index]
            if (
                record.primary_metric != "official_per_roi.macro_f1"
                or official.get("macro_f1") != record.primary_score
                or official.get("f1_per_class") != record.per_class_metrics
            ):
                raise ValueError("protocol report nuclei metric identity mismatch")
        else:
            raise ValueError("unsupported evaluation task")
        if record.gate_path:
            if record.task != "tissue":
                raise ValueError("nuclei evaluation must not carry a tissue gate")
            from puma_research.gate_v2 import validate_tissue_gate_v2

            gate = _load_json_object(record.gate_path, "gate-v2")
            validate_tissue_gate_v2(
                gate,
                expected_candidate_bound_report_path=record.protocol_report_path,
            )
        return

    if not isinstance(report.get("metrics"), dict):
        raise ValueError("protocol report schema mismatch")
    _validate_supported_protocol_identity(
        record,
        report,
        training,
        allow_historical_identity=allow_historical_identity,
    )
    _validate_bound_protocol_report(record, training, report)
    exact_report = {
        "score_scope": record.score_scope,
        "split_id": record.split_id,
        "base_prediction_id": record.base_prediction_id,
        "fold": record.fold,
    }
    for field, expected in exact_report.items():
        if report.get(field) != expected:
            raise ValueError(f"protocol report {field} mismatch")
    metrics = report["metrics"]
    if metrics.get("aggregation_method") != record.aggregation_method:
        raise ValueError("protocol report aggregation_method mismatch")
    if metrics.get("average_micro_dice") != record.primary_score:
        raise ValueError("protocol report primary metric mismatch")
    report_per_class = metrics.get("per_class")
    if not isinstance(report_per_class, dict):
        raise ValueError("protocol report per_class schema mismatch")
    report_dice = {
        name: value.get("dice")
        for name, value in report_per_class.items()
        if isinstance(value, dict)
    }
    if report_dice != record.per_class_metrics:
        raise ValueError("protocol report per-class metrics mismatch")
    metadata_path = Path(record.predictions_path) / "prediction_metadata.json"
    metadata = _load_json_object(metadata_path, "predictions metadata")
    expected_metadata = {
        "checkpoint_run_id": record.run_id,
        "checkpoint_sha256": record.checkpoint_sha256,
        "config_sha256": record.effective_config_sha256,
        "fold": record.fold,
    }
    for field, expected in expected_metadata.items():
        if metadata.get(field) != expected:
            raise ValueError(f"predictions metadata {field} mismatch")
    if not _same_path(str(metadata.get("checkpoint_path", "")), record.checkpoint_path):
        raise ValueError("predictions metadata checkpoint_path mismatch")
    _validate_prediction_completeness(record, training, report, metadata)
    if record.gate_path:
        try:
            gate = json.loads(Path(record.gate_path).read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError("gate is invalid JSON") from exc
        if not isinstance(gate, dict):
            raise ValueError("gate schema mismatch")
        candidate = gate.get("candidate_report")
        original_report_path = report.get("original_report_path")
        if (
            not isinstance(candidate, str)
            or not isinstance(original_report_path, str)
            or not _same_path(candidate, original_report_path)
        ):
            raise ValueError("gate candidate report identity mismatch")
        if gate.get("split_id") != record.split_id:
            raise ValueError("gate split identity mismatch")
        decision = gate.get("decision")
        if not isinstance(decision, dict) or decision.get("passed") is not True:
            raise ValueError("gate candidate did not pass")


def _read_rows(path: Path, *, verify_paths: bool) -> list[ExperimentRecordV2]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != LEDGER_V2_COLUMNS:
            raise ValueError("experiment ledger v2 schema mismatch")
        records: list[ExperimentRecordV2] = []
        for line_number, row in enumerate(reader, start=2):
            if None in row or any(row[name] is None for name in LEDGER_V2_COLUMNS):
                raise ValueError(f"experiment ledger v2 malformed row at line {line_number}")
            try:
                record = ExperimentRecordV2.from_row(row)
                validate_experiment_record_v2(
                    record,
                    records,
                    verify_paths=verify_paths,
                    allow_historical_identity=True,
                )
            except Exception as exc:
                raise ValueError(
                    f"experiment ledger v2 invalid row at line {line_number}: {exc}"
                ) from exc
            if any(existing.record_id == record.record_id for existing in records):
                raise ValueError(f"duplicate record_id: {record.record_id}")
            records.append(record)
    return records


def read_experiment_ledger_v2(
    path: str | Path, *, verify_paths: bool = True
) -> list[ExperimentRecordV2]:
    ledger = Path(path)
    if not ledger.is_file():
        raise FileNotFoundError(ledger)
    return _read_rows(ledger, verify_paths=verify_paths)


def preflight_experiment_ledger_v2(path: str | Path, record_id: str) -> None:
    ledger = Path(path)
    if ledger.exists() and not ledger.is_file():
        raise ValueError(f"experiment ledger v2 path is not a file: {ledger}")
    ledger.parent.mkdir(parents=True, exist_ok=True)
    if not ledger.exists():
        return
    records = _read_rows(ledger, verify_paths=True)
    if any(record.record_id == record_id for record in records):
        raise ValueError(f"duplicate record_id: {record_id}")


def _try_advisory_exclusion(descriptor: int) -> bool:
    os.lseek(descriptor, 0, os.SEEK_SET)
    try:
        if os.name == "nt":
            msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
        else:  # pragma: no cover - exercised on POSIX CI/platforms.
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        contention = {errno.EACCES, errno.EAGAIN, errno.EDEADLK}
        if exc.errno in contention or getattr(exc, "winerror", None) in {33, 36}:
            return False
        raise
    return True


def _release_advisory_exclusion(descriptor: int) -> None:
    os.lseek(descriptor, 0, os.SEEK_SET)
    if os.name == "nt":
        msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
    else:  # pragma: no cover - exercised on POSIX CI/platforms.
        fcntl.flock(descriptor, fcntl.LOCK_UN)


@contextmanager
def _experiment_ledger_lock(
    ledger: Path, *, timeout_seconds: float, version: int
):
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(float(timeout_seconds))
        or float(timeout_seconds) < 0
    ):
        raise ValueError("ledger lock timeout must be a finite non-negative number")
    lock_path = ledger.with_name(ledger.name + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + float(timeout_seconds)
    acquired = False
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        if os.fstat(descriptor).st_size < 1:
            os.lseek(descriptor, 0, os.SEEK_SET)
            if os.write(descriptor, b"\0") != 1:
                raise OSError("experiment ledger advisory guard initialization failed")
            os.fsync(descriptor)
        while not acquired:
            acquired = _try_advisory_exclusion(descriptor)
            if acquired:
                break
            if time.monotonic() >= deadline:
                raise _LedgerLockTimeoutError(
                    f"timed out acquiring experiment ledger v{version} lock: {lock_path}"
                )
            time.sleep(min(0.05, max(0.001, deadline - time.monotonic())))
        yield
    finally:
        try:
            if acquired:
                try:
                    _release_advisory_exclusion(descriptor)
                except OSError:
                    # Closing the descriptor releases OS advisory exclusion.
                    pass
        finally:
            try:
                os.close(descriptor)
            except OSError:
                pass


@contextmanager
def _experiment_ledger_v2_lock(
    ledger: Path, *, timeout_seconds: float
):
    with _experiment_ledger_lock(
        ledger, timeout_seconds=timeout_seconds, version=2
    ):
        yield


def _read_legacy_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != LEDGER_COLUMNS:
            raise ValueError("experiment ledger schema mismatch")
        rows: list[dict[str, str]] = []
        for line_number, row in enumerate(reader, start=2):
            if None in row or any(row[name] is None for name in LEDGER_COLUMNS):
                raise ValueError(
                    f"experiment ledger malformed row at line {line_number}"
                )
            rows.append(row)
    return rows


def _stage_csv_candidate(
    target: Path,
    columns: list[str],
    rows: list[dict[str, object]],
) -> Path:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        raise
    return temporary


def _stage_json_candidate(target: Path, value: object) -> Path:
    staging_directory = Path(
        tempfile.mkdtemp(
            prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
        )
    )
    temporary = staging_directory / target.name
    try:
        payload = json.dumps(value, indent=2, sort_keys=True)
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        shutil.rmtree(staging_directory, ignore_errors=True)
        raise
    return temporary


def _commit_staged_file(staged: Path, target: Path) -> None:
    os.replace(staged, target)


def _cleanup_staged_file(staged: Path | None) -> None:
    if staged is None:
        return
    try:
        if staged.is_file():
            staged.unlink()
    finally:
        parent = staged.parent
        if parent.name.endswith(".tmp") and parent.is_dir():
            shutil.rmtree(parent, ignore_errors=True)


def _dual_transaction_path(ledger_v1: Path, ledger_v2: Path) -> Path:
    identity = canonical_sha256(
        {
            "ledger_v1": str(ledger_v1.resolve()),
            "ledger_v2": str(ledger_v2.resolve()),
        }
    )[:20]
    return ledger_v2.parent / f".puma-dual-ledger-{identity}.transaction"


def _prepare_recovery_journal(
    journal: Path, targets: list[Path]
) -> None:
    if journal.exists():
        raise RuntimeError(f"dual-ledger recovery journal already exists: {journal}")
    journal.mkdir(parents=False, exist_ok=False)
    entries: list[dict[str, object]] = []
    try:
        for index, target in enumerate(targets):
            entry: dict[str, object] = {
                "path": str(target.resolve()),
                "existed": target.is_file(),
                "preimage": "",
                "sha256": "",
            }
            if target.exists() and not target.is_file():
                raise ValueError(f"transaction target is not a file: {target}")
            if target.is_file():
                preimage = journal / f"preimage-{index}.bin"
                shutil.copy2(target, preimage)
                entry["preimage"] = preimage.name
                entry["sha256"] = raw_sha256_file(preimage)
            entries.append(entry)
        manifest_path = journal / "manifest.json"
        with manifest_path.open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "schema_version": "puma_dual_ledger_recovery_v1",
                    "targets": entries,
                },
                handle,
                indent=2,
                sort_keys=True,
            )
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        shutil.rmtree(journal, ignore_errors=True)
        raise


def _restore_preimage(target: Path, preimage: Path) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.recovery.", suffix=".tmp", dir=target.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        shutil.copyfile(preimage, temporary)
        os.replace(temporary, target)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _recover_dual_transaction(journal: Path) -> None:
    manifest_path = journal / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"invalid dual-ledger recovery journal: {journal}") from exc
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != "puma_dual_ledger_recovery_v1"
        or not isinstance(manifest.get("targets"), list)
    ):
        raise RuntimeError(f"invalid dual-ledger recovery journal: {journal}")
    for entry in reversed(manifest["targets"]):
        if not isinstance(entry, dict):
            raise RuntimeError(f"invalid dual-ledger recovery journal: {journal}")
        target = Path(str(entry.get("path", "")))
        if entry.get("existed") is True:
            preimage = journal / str(entry.get("preimage", ""))
            expected_sha256 = entry.get("sha256")
            if (
                not preimage.is_file()
                or not isinstance(expected_sha256, str)
                or raw_sha256_file(preimage) != expected_sha256
            ):
                raise RuntimeError(
                    f"dual-ledger recovery preimage is invalid: {preimage}"
                )
            target.parent.mkdir(parents=True, exist_ok=True)
            _restore_preimage(target, preimage)
        else:
            if target.exists() and not target.is_file():
                raise RuntimeError(
                    f"dual-ledger recovery target is not a file: {target}"
                )
            try:
                target.unlink()
            except FileNotFoundError:
                pass
    shutil.rmtree(journal)


def _create_append_backup(path: Path) -> None:
    if not path.is_file():
        return
    backup_dir = path.parent / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        path,
        backup_dir / f"{path.stem}_{time.time_ns()}{path.suffix}",
    )


def _validate_dual_terminal_identity(
    legacy_record: ExperimentRecord,
    record_v2: ExperimentRecordV2,
    summary_path: Path,
    summary: object,
) -> None:
    if record_v2.record_type != "training":
        raise ValueError("dual-ledger terminal v2 record must be training")
    shared_fields = (
        "run_id",
        "parent_run_id",
        "status",
        "timestamp_utc",
        "task",
        "track",
        "model",
        "encoder",
        "initialization",
        "fold",
        "split_id",
        "score_scope",
        "aggregation_method",
        "base_prediction_id",
        "seed",
        "failure_reason",
    )
    for field in shared_fields:
        if getattr(legacy_record, field) != getattr(record_v2, field):
            raise ValueError(f"dual-ledger terminal {field} mismatch")
    if not same_path(legacy_record.report_path, summary_path):
        raise ValueError("dual-ledger terminal run_summary path mismatch")
    if record_v2.run_summary_path or record_v2.run_summary_sha256:
        raise ValueError("dual-ledger terminal run_summary must be transaction-owned")
    if not isinstance(summary, dict):
        raise ValueError("dual-ledger terminal run_summary must be an object")
    for field, expected in (
        ("run_id", legacy_record.run_id),
        ("status", legacy_record.status),
        ("failure_reason", legacy_record.failure_reason),
    ):
        if summary.get(field) != expected:
            raise ValueError(f"dual-ledger terminal run_summary {field} mismatch")


def _accounting_pending_path(
    ledger_v1: Path, ledger_v2: Path, summary_path: Path
) -> Path:
    identity = canonical_sha256(
        {
            "ledger_v1": str(ledger_v1.resolve()),
            "ledger_v2": str(ledger_v2.resolve()),
            "summary_path": str(summary_path.resolve()),
        }
    )[:20]
    return summary_path.parent / f".puma-dual-ledger-{identity}.accounting-pending"


def _write_fsynced_bytes(path: Path, payload: bytes) -> None:
    with path.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value, indent=2, sort_keys=True, ensure_ascii=False
    ).encode("utf-8")


def _stringify_row(
    row: Mapping[str, object], columns: list[str]
) -> dict[str, str]:
    if set(row) != set(columns):
        raise ValueError("accounting-pending recovery record schema mismatch")
    return {
        name: "" if row[name] is None else str(row[name])
        for name in columns
    }


def _legacy_record_from_row(row: Mapping[str, object]) -> ExperimentRecord:
    values = _stringify_row(row, LEDGER_COLUMNS)
    try:
        per_class_metrics = json.loads(values["per_class_metrics_json"])
        effective_config = json.loads(values["effective_config_json"])
        if not isinstance(per_class_metrics, dict) or not isinstance(
            effective_config, dict
        ):
            raise TypeError("legacy JSON fields must be objects")
        return ExperimentRecord(
            run_id=values["run_id"],
            parent_run_id=values["parent_run_id"],
            status=values["status"],
            timestamp_utc=values["timestamp_utc"],
            task=values["task"],
            track=int(values["track"]),
            model=values["model"],
            encoder=values["encoder"],
            initialization=values["initialization"],
            fold=int(values["fold"]),
            split_id=values["split_id"],
            score_scope=values["score_scope"],
            aggregation_method=values["aggregation_method"],
            base_prediction_id=values["base_prediction_id"],
            seed=int(values["seed"]),
            config_path=values["config_path"],
            config_sha256=values["config_sha256"],
            checkpoint_path=values["checkpoint_path"],
            checkpoint_sha256=values["checkpoint_sha256"],
            predictions_path=values["predictions_path"],
            predictions_sha256=values["predictions_sha256"],
            report_path=values["report_path"],
            runtime_seconds=float(values["runtime_seconds"]),
            peak_cuda_allocated_mb=float(values["peak_cuda_allocated_mb"]),
            peak_cuda_reserved_mb=float(values["peak_cuda_reserved_mb"]),
            gpu_name=values["gpu_name"],
            primary_metric=values["primary_metric"],
            primary_score=float(values["primary_score"]),
            per_class_metrics=per_class_metrics,
            effective_config=effective_config,
            failure_reason=values["failure_reason"],
        )
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(
            "invalid accounting-pending legacy recovery record"
        ) from exc


def _prepare_accounting_pending_journal(
    journal: Path,
    *,
    ledger_v1: Path,
    ledger_v2: Path,
    summary_path: Path,
    summary: object,
    legacy_record: ExperimentRecord,
    record_v2: ExperimentRecordV2,
    timeout_error: BaseException,
) -> None:
    temporary = journal.with_name(f"{journal.name}.{uuid.uuid4().hex}.tmp")
    temporary.mkdir(parents=False, exist_ok=False)
    try:
        evidence_values = {
            "intended_summary.json": summary,
            "legacy_record.json": legacy_record.to_row(),
            "v2_record_row.json": record_v2.to_row(),
        }
        evidence_hashes: dict[str, str] = {}
        for name, value in evidence_values.items():
            evidence_path = temporary / name
            _write_fsynced_bytes(evidence_path, _canonical_json_bytes(value))
            evidence_hashes[name] = raw_sha256_file(evidence_path)

        targets: list[dict[str, object]] = []
        for index, target in enumerate((summary_path, ledger_v1, ledger_v2)):
            if target.exists() and not target.is_file():
                raise ValueError(
                    f"accounting-pending target is not a file: {target}"
                )
            entry: dict[str, object] = {
                "path": str(target.resolve()),
                "existed": target.is_file(),
                "preimage": "",
                "sha256": "",
            }
            if target.is_file():
                preimage = temporary / f"preimage-{index}.bin"
                _write_fsynced_bytes(preimage, target.read_bytes())
                entry["preimage"] = preimage.name
                entry["sha256"] = raw_sha256_file(preimage)
            targets.append(entry)

        manifest = {
            "schema_version": ACCOUNTING_PENDING_SCHEMA,
            "run_id": legacy_record.run_id,
            "record_id": record_v2.record_id,
            "intended_status": legacy_record.status,
            "effective_config_sha256": record_v2.effective_config_sha256,
            "ledger_v1_path": str(ledger_v1.resolve()),
            "ledger_v2_path": str(ledger_v2.resolve()),
            "summary_path": str(summary_path.resolve()),
            "evidence_sha256": evidence_hashes,
            "targets": targets,
        }
        _write_fsynced_bytes(
            temporary / "manifest.json", _canonical_json_bytes(manifest)
        )
        pending_summary = dict(summary)
        pending_summary.update(
            {
                "status": "accounting_pending",
                "intended_status": legacy_record.status,
                "accounting_pending_reason": str(timeout_error),
                "recovery_journal_path": str(journal.resolve()),
                "recovery_manifest_sha256": raw_sha256_file(
                    temporary / "manifest.json"
                ),
                "effective_config_sha256": record_v2.effective_config_sha256,
            }
        )
        _write_fsynced_bytes(
            temporary / "pending_summary.json",
            _canonical_json_bytes(pending_summary),
        )
        try:
            os.replace(temporary, journal)
        except OSError:
            if not journal.is_dir():
                raise
            shutil.rmtree(temporary, ignore_errors=True)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def _load_accounting_pending_journal(
    journal: Path,
    *,
    ledger_v1: Path,
    ledger_v2: Path,
    summary_path: Path,
) -> tuple[
    dict[str, object],
    dict[str, object],
    dict[str, object],
    ExperimentRecord,
    ExperimentRecordV2,
]:
    manifest_path = journal / "manifest.json"
    if not journal.is_dir() or not manifest_path.is_file():
        raise ValueError("accounting-pending recovery journal is missing")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid accounting-pending recovery journal") from exc
    expected_paths = [
        str(summary_path.resolve()),
        str(ledger_v1.resolve()),
        str(ledger_v2.resolve()),
    ]
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != ACCOUNTING_PENDING_SCHEMA
        or manifest.get("summary_path") != expected_paths[0]
        or manifest.get("ledger_v1_path") != expected_paths[1]
        or manifest.get("ledger_v2_path") != expected_paths[2]
    ):
        raise ValueError("accounting-pending recovery target mismatch")
    evidence_hashes = manifest.get("evidence_sha256")
    targets = manifest.get("targets")
    if not isinstance(evidence_hashes, dict) or not isinstance(targets, list):
        raise ValueError("invalid accounting-pending recovery journal")
    if len(targets) != 3:
        raise ValueError("accounting-pending recovery target mismatch")

    for expected_path, entry in zip(expected_paths, targets):
        if not isinstance(entry, dict) or entry.get("path") != expected_path:
            raise ValueError("accounting-pending recovery target mismatch")
        if entry.get("existed") is True:
            preimage_name = entry.get("preimage")
            expected_hash = entry.get("sha256")
            if (
                not isinstance(preimage_name, str)
                or not re.fullmatch(r"preimage-[0-2]\.bin", preimage_name)
                or not isinstance(expected_hash, str)
            ):
                raise ValueError("invalid accounting-pending recovery journal")
            preimage = journal / preimage_name
            if (
                not preimage.is_file()
                or raw_sha256_file(preimage) != expected_hash
            ):
                raise ValueError("recovery evidence hash mismatch")
        elif entry.get("existed") is not False:
            raise ValueError("invalid accounting-pending recovery journal")

    loaded: dict[str, object] = {}
    for name in (
        "intended_summary.json",
        "legacy_record.json",
        "v2_record_row.json",
    ):
        evidence_path = journal / name
        expected_hash = evidence_hashes.get(name)
        if (
            not evidence_path.is_file()
            or not isinstance(expected_hash, str)
            or raw_sha256_file(evidence_path) != expected_hash
        ):
            raise ValueError("recovery evidence hash mismatch")
        try:
            loaded[name] = json.loads(evidence_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError("invalid accounting-pending recovery evidence") from exc

    intended_summary = loaded["intended_summary.json"]
    legacy_row = loaded["legacy_record.json"]
    v2_row = loaded["v2_record_row.json"]
    if (
        not isinstance(intended_summary, dict)
        or not isinstance(legacy_row, dict)
        or not isinstance(v2_row, dict)
    ):
        raise ValueError("invalid accounting-pending recovery evidence")
    legacy_record = _legacy_record_from_row(legacy_row)
    try:
        record_v2 = ExperimentRecordV2.from_row(
            _stringify_row(v2_row, LEDGER_V2_COLUMNS)
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid accounting-pending v2 recovery record") from exc
    _validate_dual_terminal_identity(
        legacy_record, record_v2, summary_path, intended_summary
    )
    if (
        manifest.get("run_id") != legacy_record.run_id
        or manifest.get("record_id") != record_v2.record_id
        or manifest.get("intended_status") != legacy_record.status
        or manifest.get("effective_config_sha256")
        != record_v2.effective_config_sha256
    ):
        raise ValueError("accounting-pending recovery identity mismatch")
    pending_path = journal / "pending_summary.json"
    try:
        pending_summary = json.loads(pending_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid accounting-pending summary evidence") from exc
    if (
        not isinstance(pending_summary, dict)
        or pending_path.read_bytes() != _canonical_json_bytes(pending_summary)
    ):
        raise ValueError("invalid accounting-pending summary evidence")
    return manifest, intended_summary, pending_summary, legacy_record, record_v2


def _persist_accounting_pending(
    *,
    ledger_v1: Path,
    ledger_v2: Path,
    summary_path: Path,
    summary: object,
    legacy_record: ExperimentRecord,
    record_v2: ExperimentRecordV2,
    timeout_error: BaseException,
) -> Path:
    journal = _accounting_pending_path(ledger_v1, ledger_v2, summary_path)
    journal_preexisting = journal.exists()
    if not journal_preexisting:
        _prepare_accounting_pending_journal(
            journal,
            ledger_v1=ledger_v1,
            ledger_v2=ledger_v2,
            summary_path=summary_path,
            summary=summary,
            legacy_record=legacy_record,
            record_v2=record_v2,
            timeout_error=timeout_error,
        )
    manifest, stored_summary, stored_pending, stored_legacy, stored_v2 = (
        _load_accounting_pending_journal(
            journal,
            ledger_v1=ledger_v1,
            ledger_v2=ledger_v2,
            summary_path=summary_path,
        )
    )
    if (
        stored_summary != summary
        or stored_legacy.to_row() != legacy_record.to_row()
        or stored_v2.to_row() != record_v2.to_row()
    ):
        raise ValueError(
            "conflicting accounting-pending recovery evidence already exists"
        )
    if journal_preexisting:
        if not summary_path.is_file():
            raise ValueError("accounting-pending summary is missing")
        try:
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError("invalid accounting-pending summary") from exc
        if existing == stored_summary:
            return journal
        if existing != stored_pending:
            raise ValueError("accounting-pending summary identity mismatch")
        return journal
    staged_pending = _stage_json_candidate(summary_path, stored_pending)
    try:
        _commit_staged_file(staged_pending, summary_path)
    finally:
        _cleanup_staged_file(staged_pending)
    return journal


def _append_dual_experiment_records_transaction(
    legacy_path: str | Path,
    legacy_record: ExperimentRecord,
    path_v2: str | Path,
    record_v2: ExperimentRecordV2,
    *,
    summary_path: str | Path,
    summary: object,
    lock_timeout_seconds: float = 10.0,
) -> None:
    """Publish one summary and matching v1/v2 rows as a recoverable transaction."""

    ledger_v1 = Path(legacy_path)
    ledger_v2 = Path(path_v2)
    terminal_summary = Path(summary_path)
    if same_path(ledger_v1, ledger_v2):
        raise ValueError("v1 and v2 ledger paths must differ")
    for path in (ledger_v1, ledger_v2, terminal_summary):
        path.parent.mkdir(parents=True, exist_ok=True)
    _validate_dual_terminal_identity(
        legacy_record, record_v2, terminal_summary, summary
    )

    lock_specs = sorted(
        ((ledger_v1, 1), (ledger_v2, 2)),
        key=lambda item: path_lock_order_key(item[0]),
    )
    staged_summary: Path | None = None
    staged_v1: Path | None = None
    staged_v2: Path | None = None
    journal = _dual_transaction_path(ledger_v1, ledger_v2)
    with ExitStack() as locks:
        for ledger, version in lock_specs:
            locks.enter_context(
                _experiment_ledger_lock(
                    ledger,
                    timeout_seconds=lock_timeout_seconds,
                    version=version,
                )
            )
        if journal.exists():
            _recover_dual_transaction(journal)
        try:
            if ledger_v1.exists() and not ledger_v1.is_file():
                raise ValueError(
                    f"experiment ledger path is not a file: {ledger_v1}"
                )
            if ledger_v2.exists() and not ledger_v2.is_file():
                raise ValueError(
                    f"experiment ledger v2 path is not a file: {ledger_v2}"
                )
            legacy_rows = _read_legacy_rows(ledger_v1) if ledger_v1.exists() else []
            if any(row["run_id"] == legacy_record.run_id for row in legacy_rows):
                raise ValueError(f"duplicate run_id: {legacy_record.run_id}")
            records_v2 = (
                _read_rows(ledger_v2, verify_paths=True)
                if ledger_v2.exists()
                else []
            )
            if any(
                existing.record_id == record_v2.record_id
                for existing in records_v2
            ):
                raise ValueError(f"duplicate record_id: {record_v2.record_id}")

            staged_summary = _stage_json_candidate(terminal_summary, summary)
            summary_sha256 = sha256_path(staged_summary)
            terminal_record_v2 = replace(
                record_v2,
                run_summary_path=str(terminal_summary.resolve()),
                run_summary_sha256=summary_sha256,
            )
            validation_record_v2 = replace(
                terminal_record_v2,
                run_summary_path=str(staged_summary.resolve()),
            )
            validate_experiment_record_v2(
                validation_record_v2, records_v2, verify_paths=True
            )

            staged_v1 = _stage_csv_candidate(
                ledger_v1,
                LEDGER_COLUMNS,
                [*legacy_rows, legacy_record.to_row()],
            )
            staged_v2 = _stage_csv_candidate(
                ledger_v2,
                LEDGER_V2_COLUMNS,
                [
                    *(existing.to_row() for existing in records_v2),
                    terminal_record_v2.to_row(),
                ],
            )
            _create_append_backup(ledger_v1)
            _create_append_backup(ledger_v2)
            targets = [terminal_summary, ledger_v1, ledger_v2]
            _prepare_recovery_journal(journal, targets)
            try:
                _commit_staged_file(staged_summary, terminal_summary)
                _commit_staged_file(staged_v1, ledger_v1)
                _commit_staged_file(staged_v2, ledger_v2)
                shutil.rmtree(journal)
            except BaseException as commit_exc:
                try:
                    if journal.exists():
                        _recover_dual_transaction(journal)
                except BaseException as recovery_exc:
                    raise RuntimeError(
                        "dual-ledger commit failed and deterministic recovery failed: "
                        f"commit={commit_exc!r}; recovery={recovery_exc!r}; "
                        f"journal={journal}"
                    ) from commit_exc
                raise
        finally:
            _cleanup_staged_file(staged_summary)
            _cleanup_staged_file(staged_v1)
            _cleanup_staged_file(staged_v2)


def append_dual_experiment_records(
    legacy_path: str | Path,
    legacy_record: ExperimentRecord,
    path_v2: str | Path,
    record_v2: ExperimentRecordV2,
    *,
    summary_path: str | Path,
    summary: object,
    lock_timeout_seconds: float = 10.0,
) -> None:
    """Publish a terminal bundle or leave immutable accounting-pending evidence."""

    ledger_v1 = Path(legacy_path)
    ledger_v2 = Path(path_v2)
    terminal_summary = Path(summary_path)
    try:
        _append_dual_experiment_records_transaction(
            ledger_v1,
            legacy_record,
            ledger_v2,
            record_v2,
            summary_path=terminal_summary,
            summary=summary,
            lock_timeout_seconds=lock_timeout_seconds,
        )
    except _LedgerLockTimeoutError as exc:
        journal = _persist_accounting_pending(
            ledger_v1=ledger_v1,
            ledger_v2=ledger_v2,
            summary_path=terminal_summary,
            summary=summary,
            legacy_record=legacy_record,
            record_v2=record_v2,
            timeout_error=exc,
        )
        raise AccountingPendingError(
            f"dual-ledger accounting pending for run {legacy_record.run_id}: "
            f"journal={journal}; cause={exc}"
        ) from exc


def _published_bundle_matches(
    ledger_v1: Path,
    ledger_v2: Path,
    summary_path: Path,
    intended_summary: dict[str, object],
    legacy_record: ExperimentRecord,
    record_v2: ExperimentRecordV2,
    *,
    lock_timeout_seconds: float,
) -> bool:
    lock_specs = sorted(
        ((ledger_v1, 1), (ledger_v2, 2)),
        key=lambda item: path_lock_order_key(item[0]),
    )
    with ExitStack() as locks:
        for ledger, version in lock_specs:
            locks.enter_context(
                _experiment_ledger_lock(
                    ledger,
                    timeout_seconds=lock_timeout_seconds,
                    version=version,
                )
            )
        if not summary_path.is_file():
            return False
        try:
            actual_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            return False
        if actual_summary != intended_summary:
            return False
        expected_v1 = _stringify_row(legacy_record.to_row(), LEDGER_COLUMNS)
        rows_v1 = _read_legacy_rows(ledger_v1) if ledger_v1.is_file() else []
        matching_v1 = [row for row in rows_v1 if row["run_id"] == legacy_record.run_id]
        if matching_v1 != [expected_v1]:
            return False
        records_v2 = (
            _read_rows(ledger_v2, verify_paths=True) if ledger_v2.is_file() else []
        )
        matching_v2 = [
            existing
            for existing in records_v2
            if existing.record_id == record_v2.record_id
        ]
        if len(matching_v2) != 1:
            return False
        expected_terminal_v2 = replace(
            record_v2,
            run_summary_path=str(summary_path.resolve()),
            run_summary_sha256=sha256_path(summary_path),
        )
        return matching_v2[0].to_row() == expected_terminal_v2.to_row()


def _already_published_terminal_matches(
    ledger_v1: Path,
    ledger_v2: Path,
    summary_path: Path,
    summary: dict[str, object],
    *,
    expected_run_id: str,
    expected_effective_config_sha256: str,
    lock_timeout_seconds: float,
) -> bool:
    lock_specs = sorted(
        ((ledger_v1, 1), (ledger_v2, 2)),
        key=lambda item: path_lock_order_key(item[0]),
    )
    with ExitStack() as locks:
        for ledger, version in lock_specs:
            locks.enter_context(
                _experiment_ledger_lock(
                    ledger,
                    timeout_seconds=lock_timeout_seconds,
                    version=version,
                )
            )
        if not ledger_v1.is_file() or not ledger_v2.is_file():
            return False
        rows_v1 = _read_legacy_rows(ledger_v1)
        records_v2 = _read_rows(ledger_v2, verify_paths=True)
        matching_v1 = [row for row in rows_v1 if row["run_id"] == expected_run_id]
        matching_v2 = [
            record
            for record in records_v2
            if record.run_id == expected_run_id and record.record_type == "training"
        ]
        if len(matching_v1) != 1 or len(matching_v2) != 1:
            return False
        row_v1 = matching_v1[0]
        record_v2 = matching_v2[0]
        status = summary.get("status")
        try:
            legacy_effective_config = json.loads(row_v1["effective_config_json"])
        except (TypeError, json.JSONDecodeError):
            return False
        return (
            status in STATUSES
            and row_v1["status"] == status
            and record_v2.status == status
            and isinstance(legacy_effective_config, dict)
            and canonical_sha256(legacy_effective_config)
            == expected_effective_config_sha256
            and record_v2.effective_config_sha256
            == expected_effective_config_sha256
            and same_path(row_v1["report_path"], summary_path)
            and same_path(record_v2.run_summary_path, summary_path)
            and record_v2.run_summary_sha256 == sha256_path(summary_path)
            and row_v1["failure_reason"] == record_v2.failure_reason
            and summary.get("failure_reason", "") == record_v2.failure_reason
        )


def recover_dual_experiment_records(
    legacy_path: str | Path,
    path_v2: str | Path,
    summary_path: str | Path,
    *,
    expected_run_id: str,
    expected_effective_config_sha256: str,
    lock_timeout_seconds: float = 10.0,
) -> str:
    """Publish a stored accounting-pending bundle without rerunning training."""

    ledger_v1 = Path(legacy_path)
    ledger_v2 = Path(path_v2)
    terminal_summary = Path(summary_path)
    if not isinstance(expected_run_id, str) or not expected_run_id:
        raise ValueError("expected run identity must be non-empty")
    if not _SHA_PATTERN.fullmatch(expected_effective_config_sha256):
        raise ValueError("expected config identity must be a SHA-256")
    if not terminal_summary.is_file():
        raise FileNotFoundError(terminal_summary)
    try:
        visible_summary = json.loads(terminal_summary.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid accounting-pending summary") from exc
    if not isinstance(visible_summary, dict):
        raise ValueError("invalid accounting-pending summary")
    if visible_summary.get("run_id") != expected_run_id:
        raise ValueError("accounting-pending run identity mismatch")

    journal = _accounting_pending_path(ledger_v1, ledger_v2, terminal_summary)
    if journal.is_dir():
        manifest, intended_summary, stored_pending, legacy_record, record_v2 = (
            _load_accounting_pending_journal(
                journal,
                ledger_v1=ledger_v1,
                ledger_v2=ledger_v2,
                summary_path=terminal_summary,
            )
        )
        if legacy_record.run_id != expected_run_id:
            raise ValueError("accounting-pending run identity mismatch")
        if record_v2.effective_config_sha256 != expected_effective_config_sha256:
            raise ValueError("accounting-pending config identity mismatch")
        if visible_summary.get("status") == "accounting_pending":
            if visible_summary != stored_pending:
                raise ValueError("accounting-pending summary identity mismatch")
        elif visible_summary != intended_summary:
            raise ValueError("accounting-pending summary evidence mismatch")

        try:
            append_dual_experiment_records(
                ledger_v1,
                legacy_record,
                ledger_v2,
                record_v2,
                summary_path=terminal_summary,
                summary=intended_summary,
                lock_timeout_seconds=lock_timeout_seconds,
            )
        except AccountingPendingError:
            raise
        except ValueError as exc:
            if "duplicate run_id" not in str(exc) and "duplicate record_id" not in str(
                exc
            ):
                raise
            if not _published_bundle_matches(
                ledger_v1,
                ledger_v2,
                terminal_summary,
                intended_summary,
                legacy_record,
                record_v2,
                lock_timeout_seconds=lock_timeout_seconds,
            ):
                raise ValueError(
                    "accounting-pending publication conflicts with existing ledger rows"
                ) from exc
            shutil.rmtree(journal)
            return "already_published"
        shutil.rmtree(journal)
        return "published"

    if visible_summary.get("status") == "accounting_pending":
        raise ValueError("accounting-pending recovery journal is missing")
    if visible_summary.get("config_sha256") != expected_effective_config_sha256:
        raise ValueError("accounting-pending config identity mismatch")
    if not _already_published_terminal_matches(
        ledger_v1,
        ledger_v2,
        terminal_summary,
        visible_summary,
        expected_run_id=expected_run_id,
        expected_effective_config_sha256=expected_effective_config_sha256,
        lock_timeout_seconds=lock_timeout_seconds,
    ):
        raise ValueError("no exact published terminal accounting state exists")
    return "already_published"


def append_experiment_record_v2(
    path: str | Path,
    record: ExperimentRecordV2,
    *,
    lock_timeout_seconds: float = 10.0,
) -> None:
    """Append under one interprocess-locked, crash-atomic transaction."""

    ledger = Path(path)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with _experiment_ledger_v2_lock(
        ledger, timeout_seconds=lock_timeout_seconds
    ):
        if ledger.exists() and not ledger.is_file():
            raise ValueError(f"experiment ledger v2 path is not a file: {ledger}")
        records: list[ExperimentRecordV2] = []
        if ledger.exists():
            records = _read_rows(ledger, verify_paths=True)
        if any(existing.record_id == record.record_id for existing in records):
            raise ValueError(f"duplicate record_id: {record.record_id}")
        validate_experiment_record_v2(record, records, verify_paths=True)
        new_row = record.to_row()
        if ledger.exists():
            backup_dir = ledger.parent / "backups"
            backup_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(
                ledger,
                backup_dir / f"{ledger.stem}_{time.time_ns()}{ledger.suffix}",
            )
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{ledger.name}.", suffix=".tmp", dir=ledger.parent
        )
        os.close(descriptor)
        temporary = Path(temporary_name)
        try:
            with temporary.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=LEDGER_V2_COLUMNS)
                writer.writeheader()
                for existing in records:
                    writer.writerow(existing.to_row())
                writer.writerow(new_row)
            temporary.replace(ledger)
        finally:
            if temporary.is_file():
                temporary.unlink()
