"""Five-fold tissue posterior OOF certification anchored to mask OOF v3."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
from PIL import Image

from .oof_producer import (
    VerifiedOOFRecord,
    audit_verified_oof_records,
    evaluate_authoritative_oof_coverage,
)
from .path_identity import is_path_within, same_path
from .provenance import sha256_path
from .tissue_posterior import (
    TISSUE_POSTERIOR_SCHEMA,
    validate_tissue_posterior_artifact,
)


TISSUE_POSTERIOR_OOF_SCHEMA = "puma_tissue_posterior_oof_v1"


@dataclass(frozen=True)
class TissuePosteriorOOFRecord:
    schema_version: str
    created_at_utc: str
    heldout_fold: int
    producer_ledger_path: str
    producer_ledger_sha256: str
    producer_record_id: str
    producer_row_sha256: str
    checkpoint_path: str
    checkpoint_sha256: str
    mask_prediction_path: str
    mask_prediction_sha256: str
    mask_prediction_metadata_path: str
    mask_prediction_metadata_sha256: str
    posterior_path: str
    posterior_sha256: str
    posterior_metadata_path: str
    posterior_metadata_sha256: str
    expected_sample_ids: list[str]
    expected_sample_ids_sha256: str

    @classmethod
    def from_dict(cls, value: object) -> "TissuePosteriorOOFRecord":
        if not isinstance(value, dict):
            raise ValueError("tissue posterior OOF record must be a JSON object")
        expected = {field.name for field in fields(cls)}
        if set(value) != expected:
            raise ValueError(
                "tissue posterior OOF schema mismatch: "
                f"missing={sorted(expected - set(value))}, "
                f"unknown={sorted(set(value) - expected)}"
            )
        return cls(**value)


@dataclass(frozen=True)
class TissuePosteriorOOFAuditReport:
    passed: bool
    certified: bool
    records: int
    verified_records: int
    unique_samples: int
    mask_oof_certified: bool
    expected_folds: list[int]
    covered_folds: list[int]
    errors: list[str]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def load_tissue_posterior_oof_manifest(
    path: str | Path,
) -> list[TissuePosteriorOOFRecord]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("tissue posterior OOF manifest is invalid JSON") from exc
    if not isinstance(payload, list):
        raise ValueError("tissue posterior OOF manifest must be a JSON list")
    return [TissuePosteriorOOFRecord.from_dict(value) for value in payload]


def _load_metadata(path: Path) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("prediction metadata is invalid") from exc
    if not isinstance(value, dict):
        raise ValueError("prediction metadata must be an object")
    return value


def _one_mask_fold(records: list[VerifiedOOFRecord]) -> VerifiedOOFRecord:
    if not records:
        raise ValueError("posterior OOF requires mask OOF records")
    first = records[0]
    expected_ids = first.expected_sample_ids
    if sorted(record.sample_id for record in records) != expected_ids:
        raise ValueError("mask OOF fold sample coverage mismatch")
    shared = (
        "heldout_fold",
        "producer_ledger_path",
        "producer_ledger_sha256",
        "producer_record_id",
        "producer_row_sha256",
        "checkpoint_path",
        "checkpoint_sha256",
        "prediction_path",
        "prediction_sha256",
        "prediction_metadata_path",
        "prediction_metadata_sha256",
        "expected_sample_ids",
        "expected_sample_ids_sha256",
    )
    for record in records[1:]:
        if any(getattr(record, field) != getattr(first, field) for field in shared):
            raise ValueError("mask OOF fold mixes producer artifacts")
    return first


def build_tissue_posterior_oof_record(
    mask_oof_records: list[VerifiedOOFRecord],
    *,
    posterior_path: str | Path,
) -> TissuePosteriorOOFRecord:
    """Build one fold posterior record from an already materialized mask fold."""

    mask = _one_mask_fold(mask_oof_records)
    posterior = Path(posterior_path).resolve(strict=False)
    posterior_metadata = posterior / "posterior_metadata.json"
    mask_metadata = Path(mask.prediction_metadata_path)
    mask_metadata_value = _load_metadata(mask_metadata)
    validate_tissue_posterior_artifact(
        posterior,
        expected_sample_ids=mask.expected_sample_ids,
        checkpoint_path=mask.checkpoint_path,
        checkpoint_sha256=mask.checkpoint_sha256,
        config_sha256=str(mask_metadata_value.get("config_sha256", "")),
        fold=mask.heldout_fold,
        mask_prediction_metadata_path=mask_metadata,
    )
    return TissuePosteriorOOFRecord(
        schema_version=TISSUE_POSTERIOR_OOF_SCHEMA,
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        heldout_fold=mask.heldout_fold,
        producer_ledger_path=mask.producer_ledger_path,
        producer_ledger_sha256=mask.producer_ledger_sha256,
        producer_record_id=mask.producer_record_id,
        producer_row_sha256=mask.producer_row_sha256,
        checkpoint_path=mask.checkpoint_path,
        checkpoint_sha256=mask.checkpoint_sha256,
        mask_prediction_path=mask.prediction_path,
        mask_prediction_sha256=mask.prediction_sha256,
        mask_prediction_metadata_path=mask.prediction_metadata_path,
        mask_prediction_metadata_sha256=mask.prediction_metadata_sha256,
        posterior_path=str(posterior),
        posterior_sha256=sha256_path(posterior),
        posterior_metadata_path=str(posterior_metadata),
        posterior_metadata_sha256=sha256_path(posterior_metadata),
        expected_sample_ids=mask.expected_sample_ids,
        expected_sample_ids_sha256=mask.expected_sample_ids_sha256,
    )


def audit_tissue_posterior_oof_records(
    records: list[TissuePosteriorOOFRecord],
    *,
    mask_oof_records: list[VerifiedOOFRecord],
    authoritative_sample_folds: Mapping[str, int],
    authoritative_image_paths: Mapping[str, str | Path],
    allowed_mask_roots: Iterable[str | Path],
    allowed_posterior_roots: Iterable[str | Path],
    forbidden_source_paths: Iterable[str | Path] = (),
) -> TissuePosteriorOOFAuditReport:
    """Certify complete posterior OOF only when its mask OOF root is certified."""

    errors: list[str] = []
    mask_report = audit_verified_oof_records(
        mask_oof_records,
        authoritative_sample_folds=authoritative_sample_folds,
        allowed_prediction_roots=allowed_mask_roots,
        forbidden_source_paths=forbidden_source_paths,
    )
    if not mask_report.certified:
        errors.append("bound mask OOF v3 is not certified")
        errors.extend(f"mask OOF: {error}" for error in mask_report.errors)
    posterior_roots = list(allowed_posterior_roots)
    if not posterior_roots:
        errors.append("posterior OOF requires at least one allowed posterior root")
    forbidden = list(forbidden_source_paths)
    masks_by_fold: dict[int, list[VerifiedOOFRecord]] = {}
    for mask in mask_oof_records:
        masks_by_fold.setdefault(mask.heldout_fold, []).append(mask)

    seen_folds: set[int] = set()
    validated_sample_folds: list[tuple[str, int]] = []
    verified = 0
    for index, record in enumerate(records):
        try:
            if record.schema_version != TISSUE_POSTERIOR_OOF_SCHEMA:
                raise ValueError("tissue posterior OOF schema version mismatch")
            if record.heldout_fold in seen_folds:
                raise ValueError("duplicate posterior OOF fold")
            seen_folds.add(record.heldout_fold)
            mask = _one_mask_fold(masks_by_fold.get(record.heldout_fold, []))
            bindings = {
                "producer_ledger_path": mask.producer_ledger_path,
                "producer_ledger_sha256": mask.producer_ledger_sha256,
                "producer_record_id": mask.producer_record_id,
                "producer_row_sha256": mask.producer_row_sha256,
                "checkpoint_path": mask.checkpoint_path,
                "checkpoint_sha256": mask.checkpoint_sha256,
                "mask_prediction_path": mask.prediction_path,
                "mask_prediction_sha256": mask.prediction_sha256,
                "mask_prediction_metadata_path": mask.prediction_metadata_path,
                "mask_prediction_metadata_sha256": mask.prediction_metadata_sha256,
                "expected_sample_ids": mask.expected_sample_ids,
                "expected_sample_ids_sha256": mask.expected_sample_ids_sha256,
            }
            for field, expected in bindings.items():
                observed = getattr(record, field)
                if field.endswith("_path"):
                    if not same_path(str(observed), str(expected)):
                        raise ValueError(f"posterior OOF {field} binding mismatch")
                elif observed != expected:
                    raise ValueError(f"posterior OOF {field} binding mismatch")

            posterior = Path(record.posterior_path)
            if (
                not posterior.is_dir()
                or sha256_path(posterior) != record.posterior_sha256
            ):
                raise ValueError("posterior OOF directory path/hash mismatch")
            if not any(is_path_within(posterior, root) for root in posterior_roots):
                raise ValueError("posterior OOF directory is outside allowed roots")
            if any(same_path(posterior, source) for source in forbidden):
                raise ValueError("posterior OOF directory is a forbidden source")
            metadata_path = posterior / "posterior_metadata.json"
            if (
                not same_path(record.posterior_metadata_path, metadata_path)
                or not metadata_path.is_file()
                or sha256_path(metadata_path) != record.posterior_metadata_sha256
            ):
                raise ValueError("posterior OOF metadata path/hash mismatch")
            if any(
                same_path(path, source)
                for path in posterior.iterdir()
                for source in forbidden
            ):
                raise ValueError("posterior OOF content reuses a forbidden source")
            mask_metadata = _load_metadata(Path(mask.prediction_metadata_path))
            validate_tissue_posterior_artifact(
                posterior,
                expected_sample_ids=mask.expected_sample_ids,
                checkpoint_path=mask.checkpoint_path,
                checkpoint_sha256=mask.checkpoint_sha256,
                config_sha256=str(mask_metadata.get("config_sha256", "")),
                fold=mask.heldout_fold,
                mask_prediction_metadata_path=mask.prediction_metadata_path,
            )
            for sample_id in mask.expected_sample_ids:
                image_path_value = authoritative_image_paths.get(sample_id)
                if image_path_value is None:
                    raise ValueError("authoritative image path is missing")
                image_path = Path(image_path_value)
                try:
                    with Image.open(image_path) as image:
                        width, height = image.size
                    with np.load(
                        posterior / f"{sample_id}_tissue_posterior.npz",
                        allow_pickle=False,
                    ) as archive:
                        shape = tuple(archive["posterior"].shape)
                except Exception as exc:
                    raise ValueError("posterior/image spatial validation failed") from exc
                if shape[:2] != (height, width):
                    raise ValueError("posterior spatial shape differs from authoritative ROI")
                validated_sample_folds.append((sample_id, record.heldout_fold))
            verified += 1
        except Exception as exc:
            errors.append(f"record {index} fold {record.heldout_fold}: {exc}")

    coverage = evaluate_authoritative_oof_coverage(
        validated_sample_folds, authoritative_sample_folds
    )
    errors.extend(str(error) for error in coverage["errors"])
    unique_samples = len({sample_id for sample_id, _ in validated_sample_folds})
    return TissuePosteriorOOFAuditReport(
        passed=not errors,
        certified=(
            bool(records)
            and mask_report.certified
            and coverage["passed"] is True
            and not errors
        ),
        records=len(records),
        verified_records=verified,
        unique_samples=unique_samples,
        mask_oof_certified=mask_report.certified,
        expected_folds=list(coverage["expected_folds"]),
        covered_folds=list(coverage["covered_folds"]),
        errors=sorted(set(errors)),
    )
