"""Stable provenance hashes and an append-only experiment ledger."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path


LEDGER_COLUMNS = [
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
    "config_path",
    "config_sha256",
    "checkpoint_path",
    "checkpoint_sha256",
    "predictions_path",
    "predictions_sha256",
    "report_path",
    "runtime_seconds",
    "peak_cuda_allocated_mb",
    "peak_cuda_reserved_mb",
    "gpu_name",
    "primary_metric",
    "primary_score",
    "per_class_metrics_json",
    "effective_config_json",
    "failure_reason",
]


def canonical_sha256(value: object) -> str:
    """Hash a JSON-compatible value using a canonical dictionary ordering."""

    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sha256_path(path: str | Path) -> str:
    """Hash one file or all files in a directory using relative file names."""

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if not path.is_file() and not path.is_dir():
        raise ValueError(f"unsupported path type: {path}")

    digest = hashlib.sha256()
    if path.is_file():
        files = [path]
    else:
        files = sorted(
            (item for item in path.rglob("*") if item.is_file()),
            key=lambda item: item.relative_to(path).as_posix(),
        )
    for item in files:
        relative = item.name if path.is_file() else item.relative_to(path).as_posix()
        digest.update(relative.encode("utf-8"))
        with item.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def make_run_id(task: str, fold: int, config: dict) -> str:
    """Build a reproducible run identifier from task, fold, and config."""

    return f"{task}_fold{fold}_{canonical_sha256(config)[:12]}"


@dataclass(frozen=True)
class ExperimentRecord:
    run_id: str
    parent_run_id: str
    status: str
    timestamp_utc: str
    task: str
    track: int
    model: str
    encoder: str
    initialization: str
    fold: int
    split_id: str
    score_scope: str
    aggregation_method: str
    base_prediction_id: str
    seed: int
    config_path: str
    config_sha256: str
    checkpoint_path: str
    checkpoint_sha256: str
    predictions_path: str
    predictions_sha256: str
    report_path: str
    runtime_seconds: float
    peak_cuda_allocated_mb: float
    peak_cuda_reserved_mb: float
    gpu_name: str
    primary_metric: str
    primary_score: float
    per_class_metrics: dict[str, object]
    effective_config: dict[str, object]
    failure_reason: str

    def to_row(self) -> dict[str, object]:
        """Serialize the record into the exact ledger schema."""

        raw = asdict(self)
        raw["per_class_metrics_json"] = json.dumps(
            raw.pop("per_class_metrics"), sort_keys=True, separators=(",", ":")
        )
        raw["effective_config_json"] = json.dumps(
            raw.pop("effective_config"), sort_keys=True, separators=(",", ":")
        )
        missing = [name for name in LEDGER_COLUMNS if name not in raw]
        extra = [name for name in raw if name not in LEDGER_COLUMNS]
        if missing or extra:
            raise ValueError(f"record schema mismatch: missing={missing}, extra={extra}")
        return {name: raw[name] for name in LEDGER_COLUMNS}

    @classmethod
    def minimal_completed(
        cls,
        run_id: str,
        task: str,
        fold: int,
        config_sha256: str,
    ) -> "ExperimentRecord":
        """Create a complete minimal record for tests and lightweight runs."""

        return cls(
            run_id=run_id,
            parent_run_id="",
            status="completed",
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            task=task,
            track=1,
            model="test",
            encoder="test",
            initialization="none",
            fold=fold,
            split_id=f"test_fold{fold}",
            score_scope="fair_cv",
            aggregation_method="tissue_micro",
            base_prediction_id="test_base",
            seed=2026,
            config_path="test.yaml",
            config_sha256=config_sha256,
            checkpoint_path="",
            checkpoint_sha256="",
            predictions_path="",
            predictions_sha256="",
            report_path="",
            runtime_seconds=0.0,
            peak_cuda_allocated_mb=0.0,
            peak_cuda_reserved_mb=0.0,
            gpu_name="cpu",
            primary_metric="test",
            primary_score=0.0,
            per_class_metrics={},
            effective_config={},
            failure_reason="",
        )


def _remove_temporary_file(path: Path) -> None:
    if path.is_file():
        path.unlink()


def atomic_write_json(path: str | Path, value: object) -> None:
    """Atomically replace a JSON file, leaving the old file intact on failure."""

    path = Path(path)
    if path.exists() and not path.is_file():
        raise ValueError(f"JSON output path is not a file: {path}")
    payload = json.dumps(value, indent=2, sort_keys=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        temporary.write_text(payload, encoding="utf-8")
        temporary.replace(path)
    finally:
        _remove_temporary_file(temporary)


def _read_existing_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != LEDGER_COLUMNS:
            raise ValueError("experiment ledger schema mismatch")
        rows: list[dict[str, str]] = []
        for line_number, row in enumerate(reader, start=2):
            if None in row or any(row[name] is None for name in LEDGER_COLUMNS):
                raise ValueError(f"experiment ledger malformed row at line {line_number}")
            rows.append(row)
    return rows


def append_experiment_record(path: str | Path, record: ExperimentRecord) -> None:
    """Append one uniquely identified record through an atomic full-file rewrite."""

    path = Path(path)
    if path.exists() and not path.is_file():
        raise ValueError(f"experiment ledger path is not a file: {path}")

    new_row = record.to_row()
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    if path.exists():
        rows.extend(_read_existing_rows(path))
        if any(row["run_id"] == record.run_id for row in rows):
            raise ValueError(f"duplicate run_id: {record.run_id}")
        backup_dir = path.parent / "backups"
        backup_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, backup_dir / f"{path.stem}_{time.time_ns()}{path.suffix}")

    rows.append(new_row)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=LEDGER_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
    finally:
        _remove_temporary_file(temporary)
