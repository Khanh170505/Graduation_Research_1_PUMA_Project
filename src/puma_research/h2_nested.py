"""Pure contracts for the preregistered Track-1 H2 nested experiment."""

from __future__ import annotations

import hashlib
import itertools
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from .geojson_io import PolygonObject, read_geojson, read_multiple_polygons
from .metrics import confusion_matrix_by_centroid
from .nuclei_instance_targets import annotate_instance_targets
from .official_evaluator_adapter import (
    _features,
    _pinned_match_trace,
    _scores_from_counts,
    aggregate_nuclei_report_results,
    evaluate_nuclei_payload,
    load_exact_reference_coverage,
)
from .path_identity import is_path_within, same_path
from .provenance import canonical_sha256, sha256_path
from .protocol_registry import get_evaluator_spec


H2_SPLIT_SCHEMA = "puma_h2_fold0_dev_confirmation_v1"
H2_SPLIT_SALT = "puma_h2_fold0_dev_confirmation_v1"
H2_VARIANTS = ("N", "N_H", "N_U", "N_M", "N_U_M")
H2_PREPARE_SCHEMA = "puma_h2_nested_prepare_v1"
H2_DEV_TARGET_SCHEMA = "puma_h2_development_targets_v1"
H2_DEV_TARGET_ARRAYS = frozenset(
    {
        "polygon_index",
        "keep_target",
        "class_target",
        "matched_distance",
        "base_correct",
    }
)
H2_SPLIT_CSV_COLUMNS = (
    "sample_id",
    "stratum",
    "digest_sha256",
    "role",
    "inner_digest_sha256",
    "inner_fold",
)
H2_GATE_PARAMETER_ORDER = (
    "residual_lambda",
    "nuclei_entropy_min",
    "tissue_entropy_max",
    "proposal_margin_min",
    "keep_threshold",
)
H2_PREPARE_CODE_SOURCES = frozenset(
    {
        "prepare_h2_nested",
        "geojson_io",
        "h2_nested",
        "instance_export",
        "labels",
        "nuclei_context",
        "path_identity",
        "protocol_registry",
        "provenance",
        "provenance_v2",
    }
)
H2_BOUND_CONTEXT_INPUTS = frozenset(
    {
        "checkpoint",
        "prediction",
        "tissue_posterior",
        "tissue_oof_manifest",
        "fold_manifest",
        "tissue_ground_truth_manifest",
        "producer_ledger",
        "prediction_metadata",
        "mask_oof_manifest",
        "tissue_oof_audit_report",
        "tissue_posterior_metadata",
    }
)
H2_DEV_TARGET_CODE_SOURCES = frozenset(
    {
        "build_h2_dev_targets",
        "geojson_io",
        "h2_nested",
        "instance_export",
        "labels",
        "metrics",
        "nuclei_context",
        "nuclei_instance_targets",
        "path_identity",
        "provenance",
        "provenance_v2",
        "protocol_registry",
    }
)
H2_SELECTION_SCHEMA = "puma_h2_nested_selection_v1"
H2_FREEZE_SCHEMA = "puma_h2_nested_freeze_v1"
H2_SELECTION_CODE_SOURCES = frozenset(
    {
        "select_h2_nested",
        "geojson_io",
        "h2_nested",
        "instance_export",
        "labels",
        "metrics",
        "nuclei_context",
        "nuclei_instance_targets",
        "official_evaluator_adapter",
        "path_identity",
        "protocol_registry",
        "provenance",
        "provenance_v2",
    }
)
H2_GATE_GRID = {
    "residual_lambda": [0.25, 0.50, 0.75],
    "nuclei_entropy_min": [0.00, 0.85, 0.95],
    "tissue_entropy_max": [0.20, 0.35, 0.50],
    "proposal_margin_min": [0.00, 0.10],
    "keep_threshold": [0.00, 0.20, 0.35],
}


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _stratum(sample_id: str) -> str:
    if sample_id.startswith("training_set_metastatic_"):
        return "metastatic"
    if sample_id.startswith("training_set_primary_"):
        return "primary"
    raise ValueError(f"H2 split cannot derive stratum from sample ID {sample_id!r}")


def build_nested_split(sample_ids: Sequence[str]) -> list[dict[str, object]]:
    """Return the immutable 28/14 fold-0 development/confirmation split."""

    values = [str(value) for value in sample_ids]
    if len(values) != 42 or len(set(values)) != 42:
        raise ValueError("H2 split requires exactly 42 unique fold-0 sample IDs")
    by_stratum: dict[str, list[dict[str, object]]] = {
        "metastatic": [],
        "primary": [],
    }
    for sample_id in values:
        stratum = _stratum(sample_id)
        by_stratum[stratum].append(
            {
                "sample_id": sample_id,
                "stratum": stratum,
                "digest_sha256": _digest(f"{H2_SPLIT_SALT}\0{sample_id}"),
            }
        )
    rows: list[dict[str, object]] = []
    for stratum in ("metastatic", "primary"):
        ordered = sorted(
            by_stratum[stratum],
            key=lambda row: (str(row["digest_sha256"]), str(row["sample_id"])),
        )
        if len(ordered) != 21:
            raise ValueError("H2 split requires 21 samples in each fixed stratum")
        development = ordered[:14]
        confirmation = ordered[14:]
        inner_order = sorted(
            development,
            key=lambda row: (
                _digest(f"{H2_SPLIT_SALT}\0inner\0{row['sample_id']}"),
                str(row["sample_id"]),
            ),
        )
        inner_by_id = {
            str(row["sample_id"]): index % 4
            for index, row in enumerate(inner_order)
        }
        for row in development:
            sample_id = str(row["sample_id"])
            rows.append(
                {
                    **row,
                    "role": "development",
                    "inner_digest_sha256": _digest(
                        f"{H2_SPLIT_SALT}\0inner\0{sample_id}"
                    ),
                    "inner_fold": inner_by_id[sample_id],
                }
            )
        for row in confirmation:
            rows.append(
                {
                    **row,
                    "role": "confirmation",
                    "inner_digest_sha256": None,
                    "inner_fold": None,
                }
            )
    return sorted(rows, key=lambda row: str(row["sample_id"]))


def split_rows_frame(rows: Sequence[Mapping[str, object]]) -> pd.DataFrame:
    """Serialize split rows without allowing pandas to coerce blanks to NaN."""

    frame = pd.DataFrame(rows, columns=H2_SPLIT_CSV_COLUMNS)
    if tuple(frame.columns) != H2_SPLIT_CSV_COLUMNS:
        raise ValueError("H2 split row columns are invalid")
    frame["inner_fold"] = [
        "" if row.get("inner_fold") is None else str(int(row["inner_fold"]))
        for row in rows
    ]
    frame["inner_digest_sha256"] = [
        ""
        if row.get("inner_digest_sha256") is None
        else str(row["inner_digest_sha256"])
        for row in rows
    ]
    return frame


def validate_dev_target_arrays(
    arrays: Mapping[str, np.ndarray],
    *,
    source_label_index: np.ndarray,
    matching_radius: float = 15.0,
) -> None:
    """Validate a dev-only two-head target archive against source node order."""

    if set(arrays) != H2_DEV_TARGET_ARRAYS:
        raise ValueError("H2 development target arrays are incomplete")
    source = np.asarray(source_label_index)
    rows = len(source)
    expected_shapes = {
        "polygon_index": ((rows,), np.dtype("int32")),
        "keep_target": ((rows,), np.dtype("uint8")),
        "class_target": ((rows,), np.dtype("int8")),
        "matched_distance": ((rows,), np.dtype("float32")),
        "base_correct": ((rows,), np.dtype("uint8")),
    }
    for name, (shape, dtype) in expected_shapes.items():
        value = np.asarray(arrays[name])
        if value.shape != shape or value.dtype != dtype:
            raise ValueError(f"H2 development target {name} shape/dtype mismatch")
    if not np.array_equal(arrays["polygon_index"], np.arange(rows, dtype=np.int32)):
        raise ValueError("H2 development target polygon order mismatch")
    keep = arrays["keep_target"].astype(bool)
    base_correct = arrays["base_correct"].astype(bool)
    class_target = arrays["class_target"].astype(np.int64)
    distance = arrays["matched_distance"]
    if np.any((arrays["keep_target"] != 0) & (arrays["keep_target"] != 1)):
        raise ValueError("H2 keep target is not binary")
    if np.any((arrays["base_correct"] != 0) & (arrays["base_correct"] != 1)):
        raise ValueError("H2 base-correct target is not binary")
    if np.any(class_target[keep] < 0) or np.any(class_target[keep] > 2):
        raise ValueError("H2 matched class target is outside Track 1")
    if np.any(class_target[~keep] != -1):
        raise ValueError("H2 unmatched node has a class target")
    if np.any(~np.isfinite(distance[keep])) or np.any(distance[keep] < 0.0) or np.any(
        distance[keep] >= float(matching_radius)
    ):
        raise ValueError("H2 matched distance violates the strict radius")
    if np.any(~np.isnan(distance[~keep])):
        raise ValueError("H2 unmatched distance must be NaN")
    expected_correct = keep & (source.astype(np.int64) == class_target)
    if not np.array_equal(base_correct, expected_correct):
        raise ValueError("H2 base-correct target is inconsistent")


def _target_arrays_from_annotation(
    annotated: pd.DataFrame, classes: Sequence[str]
) -> dict[str, np.ndarray]:
    class_to_index = {label: index for index, label in enumerate(classes)}
    keep = annotated["matched_gt"].astype(bool).to_numpy()
    class_target = np.full(len(annotated), -1, dtype=np.int8)
    for index, label in enumerate(annotated["matched_gt_class"].astype(str)):
        if keep[index]:
            if label not in class_to_index:
                raise ValueError("H2 development target contains an unknown GT class")
            class_target[index] = class_to_index[label]
    distance = annotated["matched_distance"].to_numpy(dtype=np.float32)
    distance[~keep] = np.nan
    return {
        "polygon_index": np.arange(len(annotated), dtype=np.int32),
        "keep_target": keep.astype(np.uint8),
        "class_target": class_target,
        "matched_distance": distance,
        "base_correct": annotated["base_correct"].astype(bool).to_numpy(dtype=np.uint8),
    }


def build_dev_target_arrays(
    *,
    sample_id: str,
    source_objects: Sequence[object],
    gt_objects: Sequence[object],
    classes: Sequence[str],
    matching_radius: float = 15.0,
) -> dict[str, np.ndarray]:
    """Match one dev ROI while preserving exact source polygon ordering."""

    frame = pd.DataFrame(
        {
            "sample_id": [sample_id] * len(source_objects),
            "x": [float(obj.centroid[0]) for obj in source_objects],
            "y": [float(obj.centroid[1]) for obj in source_objects],
            "pred_class": [str(obj.label) for obj in source_objects],
            "score": [float(obj.score) for obj in source_objects],
        }
    )
    annotated = annotate_instance_targets(
        frame,
        {sample_id: list(gt_objects)},
        distance_threshold=matching_radius,
    )
    arrays = _target_arrays_from_annotation(annotated, classes)
    source_labels = np.asarray(
        [classes.index(str(obj.label)) for obj in source_objects], dtype=np.uint8
    )
    validate_dev_target_arrays(
        arrays,
        source_label_index=source_labels,
        matching_radius=matching_radius,
    )
    return arrays


def validate_dev_target_relational_bindings(
    *,
    target: Mapping[str, object],
    prepare: Mapping[str, object],
    context: Mapping[str, object],
    fold_frame: pd.DataFrame,
    ground_truth_inputs: Mapping[str, object],
    development_sample_ids: Sequence[str],
) -> None:
    """Bind target-declared sources back to prepare/context/fold authorities."""

    for prepare_path_field, prepare_hash_field, context_path_field, context_hash_field in (
        ("context_path", "context_sha256", "context_path", None),
        ("base_prediction_path", "base_prediction_sha256", "prediction_path", "prediction_sha256"),
        ("fold_manifest_path", "fold_manifest_sha256", "fold_manifest_path", "fold_manifest_sha256"),
    ):
        prepare_path = prepare.get(prepare_path_field)
        context_path = context.get(context_path_field)
        if not isinstance(prepare_path, str) or not isinstance(context_path, str) or not same_path(
            prepare_path, context_path
        ):
            raise ValueError(f"H2 target relational {prepare_path_field} mismatch")
        prepare_sha = prepare.get(prepare_hash_field)
        context_sha = (
            sha256_path(context_path)
            if context_hash_field is None
            else context.get(context_hash_field)
        )
        if not isinstance(prepare_sha, str) or prepare_sha != context_sha:
            raise ValueError(f"H2 target relational {prepare_hash_field} mismatch")
        target_path = target.get(prepare_path_field)
        target_sha = target.get(prepare_hash_field)
        if not isinstance(target_path, str) or not same_path(target_path, context_path):
            raise ValueError(f"H2 target-declared {prepare_path_field} mismatch")
        if not isinstance(target_sha, str) or target_sha != context_sha:
            raise ValueError(f"H2 target-declared {prepare_hash_field} mismatch")
    context_metadata_path = Path(str(context["context_path"])) / "feature_metadata.json"
    if not same_path(str(target.get("context_metadata_path", "")), context_metadata_path):
        raise ValueError("H2 target-declared context metadata path mismatch")
    if target.get("context_metadata_sha256") != sha256_path(context_metadata_path):
        raise ValueError("H2 target-declared context metadata hash mismatch")
    prepare_metadata_path = Path(str(target.get("prepare_path", ""))) / "prepare_metadata.json"
    if not same_path(str(target.get("prepare_metadata_path", "")), prepare_metadata_path):
        raise ValueError("H2 target-declared prepare metadata path mismatch")
    if target.get("prepare_metadata_sha256") != sha256_path(prepare_metadata_path):
        raise ValueError("H2 target-declared prepare metadata hash mismatch")
    ids = [str(value) for value in development_sample_ids]
    if len(ids) != len(set(ids)) or set(ground_truth_inputs) != set(ids):
        raise ValueError("H2 target relational development coverage mismatch")
    if not {"sample_id", "nuclei_geojson"}.issubset(fold_frame.columns):
        raise ValueError("H2 target relational fold manifest columns are missing")
    authoritative = {
        str(row.sample_id): str(row.nuclei_geojson)
        for row in fold_frame.itertuples(index=False)
        if str(row.sample_id) in set(ids)
    }
    if set(authoritative) != set(ids):
        raise ValueError("H2 target relational fold GT coverage mismatch")
    for sample_id in ids:
        evidence = ground_truth_inputs[sample_id]
        if not isinstance(evidence, Mapping) or not isinstance(evidence.get("path"), str):
            raise ValueError("H2 target relational GT evidence is invalid")
        if not same_path(str(evidence["path"]), authoritative[sample_id]):
            raise ValueError("H2 target relational GT path mismatch")


def _validate_snapshot_manifest(
    manifest: object,
    fingerprint: object,
    *,
    required_logical_paths: frozenset[str],
    declared_root: Path,
    physical_root: Path,
) -> None:
    if not isinstance(manifest, dict) or not isinstance(manifest.get("entries"), list):
        raise ValueError("H2 code manifest is invalid")
    entries = manifest["entries"]
    logical = [entry.get("logical_path") for entry in entries if isinstance(entry, dict)]
    if (
        logical != sorted(logical)
        or len(logical) != len(set(logical))
        or set(logical) != required_logical_paths
    ):
        raise ValueError("H2 code manifest logical sources mismatch")
    physical_files: set[Path] = set()
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"logical_path", "path", "sha256"}:
            raise ValueError("H2 code manifest entry is invalid")
        declared_path = Path(str(entry["path"])).resolve(strict=False)
        try:
            relative = declared_path.relative_to(declared_root.resolve(strict=False))
        except ValueError as exc:
            raise ValueError("H2 code snapshot escaped its declared root") from exc
        physical = physical_root / relative
        if not physical.is_file() or sha256_path(physical) != entry["sha256"]:
            raise ValueError("H2 code snapshot path/hash mismatch")
        physical_files.add(physical.resolve())
    observed_files = {path.resolve() for path in physical_root.rglob("*") if path.is_file()}
    observed_directories = {
        path.resolve() for path in physical_root.rglob("*") if path.is_dir()
    }
    if observed_files != physical_files or observed_directories != expected_snapshot_directories(
        list(physical_files), physical_root
    ):
        raise ValueError("H2 code snapshot contains unmanifested content")
    if fingerprint != canonical_sha256(manifest):
        raise ValueError("H2 code manifest fingerprint mismatch")


def validate_h2_dev_target_artifact(
    target_dir: str | Path,
    *,
    declared_target_dir: str | Path | None = None,
) -> dict[str, object]:
    """Recompute and validate the development-only target materialization."""

    root = Path(target_dir)
    declared = (
        root.resolve(strict=False)
        if declared_target_dir is None
        else Path(declared_target_dir).resolve(strict=False)
    )
    metadata_path = root / "target_metadata.json"
    if not root.is_dir() or not metadata_path.is_file():
        raise ValueError("H2 development target artifact is incomplete")
    metadata = _load_json(metadata_path, "H2 development target metadata")
    expected = {
        "schema_version": H2_DEV_TARGET_SCHEMA,
        "score_scope": "fold0_nested_confirmation",
        "experimental_role": "development_target_materialization",
        "fold": 0,
        "track": 1,
        "matching_radius": 15.0,
        "confirmation_ground_truth_opened": False,
        "model_input_allowed": False,
        "oof_context_manifest_allowed": False,
    }
    for field, value in expected.items():
        if metadata.get(field) != value:
            raise ValueError(f"H2 development target metadata {field} mismatch")
    for path_field, hash_field in (
        ("prepare_path", "prepare_sha256"),
        ("prepare_metadata_path", "prepare_metadata_sha256"),
        ("context_path", "context_sha256"),
        ("context_metadata_path", "context_metadata_sha256"),
        ("base_prediction_path", "base_prediction_sha256"),
        ("fold_manifest_path", "fold_manifest_sha256"),
        ("matcher_path", "matcher_sha256"),
    ):
        path_value = metadata.get(path_field)
        hash_value = metadata.get(hash_field)
        if not isinstance(path_value, str) or not isinstance(hash_value, str):
            raise ValueError(f"H2 development target {path_field} binding is invalid")
        if not Path(path_value).exists() or sha256_path(path_value) != hash_value:
            raise ValueError(f"H2 development target {path_field} path/hash mismatch")
    prepare = validate_h2_prepare_artifact(str(metadata["prepare_path"]))
    from .nuclei_context import validate_nuclei_context_artifact_from_metadata

    context_metadata = validate_nuclei_context_artifact_from_metadata(
        str(metadata["context_path"])
    )
    split = _load_json(
        Path(str(prepare["split_manifest_path"])), "bound H2 split manifest"
    )
    dev_rows = [row for row in split["rows"] if row["role"] == "development"]
    dev_ids = [str(row["sample_id"]) for row in dev_rows]
    if metadata.get("sample_ids") != dev_ids or metadata.get("samples") != 28:
        raise ValueError("H2 development target sample coverage mismatch")
    gt_inputs = metadata.get("ground_truth_inputs")
    if not isinstance(gt_inputs, dict) or set(gt_inputs) != set(dev_ids):
        raise ValueError("H2 development target GT evidence mismatch")
    try:
        fold_frame = pd.read_csv(
            str(context_metadata["fold_manifest_path"]),
            usecols=["sample_id", "nuclei_geojson"],
        )
    except (OSError, UnicodeError, ValueError) as exc:
        raise ValueError("H2 development target bound fold manifest cannot be read") from exc
    validate_dev_target_relational_bindings(
        target=metadata,
        prepare=prepare,
        context=context_metadata,
        fold_frame=fold_frame,
        ground_truth_inputs=gt_inputs,
        development_sample_ids=dev_ids,
    )
    files = metadata.get("files")
    if not isinstance(files, dict) or set(files) != set(dev_ids):
        raise ValueError("H2 development target file evidence mismatch")
    expected_files = {f"{sample_id}_targets.npz" for sample_id in dev_ids} | {
        "target_metadata.json"
    }
    if {path.name for path in root.iterdir() if path.is_file()} != expected_files or {
        path.name for path in root.iterdir() if path.is_dir()
    } != {"provenance"}:
        raise ValueError("H2 development target directory is not closed-world")
    classes = ["nuclei_tumor", "nuclei_lymphocyte", "nuclei_other"]
    total = matched = corrected = false_positive = 0
    context = Path(str(metadata["context_path"]))
    predictions = Path(str(metadata["base_prediction_path"]))
    for sample_id in dev_ids:
        gt_evidence = gt_inputs[sample_id]
        if (
            not isinstance(gt_evidence, dict)
            or set(gt_evidence) != {"path", "sha256"}
            or sha256_path(gt_evidence["path"]) != gt_evidence["sha256"]
        ):
            raise ValueError("H2 development target GT path/hash mismatch")
        source_objects = read_multiple_polygons(
            predictions / f"{sample_id}_nuclei.json"
        )
        gt_objects = read_geojson(gt_evidence["path"], collapse_track=1)
        expected_arrays = build_dev_target_arrays(
            sample_id=sample_id,
            source_objects=source_objects,
            gt_objects=gt_objects,
            classes=classes,
            matching_radius=15.0,
        )
        target_path = root / f"{sample_id}_targets.npz"
        evidence = files[sample_id]
        if (
            not isinstance(evidence, dict)
            or set(evidence) != {"path", "sha256", "rows"}
            or not same_path(str(evidence["path"]), declared / target_path.name)
            or evidence["sha256"] != sha256_path(target_path)
            or evidence["rows"] != len(source_objects)
        ):
            raise ValueError("H2 development target NPZ evidence mismatch")
        with np.load(context / f"{sample_id}_nuclei_context_features.npz", allow_pickle=False) as archive:
            source_labels = np.asarray(archive["source_label_index"])
        with np.load(target_path, allow_pickle=False) as archive:
            arrays = {name: np.asarray(archive[name]) for name in archive.files}
        validate_dev_target_arrays(arrays, source_label_index=source_labels)
        for name in H2_DEV_TARGET_ARRAYS:
            if not np.array_equal(
                arrays[name], expected_arrays[name], equal_nan=True
            ):
                raise ValueError(f"H2 development target recomputation mismatch: {name}")
        keep = arrays["keep_target"].astype(bool)
        total += len(keep)
        matched += int(keep.sum())
        corrected += int((keep & ~arrays["base_correct"].astype(bool)).sum())
        false_positive += int((~keep).sum())
    if metadata.get("counts") != {
        "nodes": total,
        "matched": matched,
        "wrong_class_matches": corrected,
        "false_positive_nodes": false_positive,
    }:
        raise ValueError("H2 development target aggregate counts mismatch")
    provenance = metadata.get("code_provenance_root")
    if not isinstance(provenance, str):
        raise ValueError("H2 development target provenance root is invalid")
    declared_code = Path(provenance).resolve(strict=False)
    try:
        relative = declared_code.relative_to(declared)
    except ValueError as exc:
        raise ValueError("H2 development target provenance layout mismatch") from exc
    _validate_snapshot_manifest(
        metadata.get("code_manifest"),
        metadata.get("code_fingerprint"),
        required_logical_paths=H2_DEV_TARGET_CODE_SOURCES,
        declared_root=declared_code,
        physical_root=root / relative,
    )
    return metadata


def validate_h2_cached_smoke_inputs(
    *,
    context_dir: str | Path,
    targets_dir: str | Path,
    sample_ids: Sequence[str],
    output_path: str | Path,
) -> tuple[dict[str, object], dict[str, object]]:
    """Bind a four-ROI smoke to certified caches without reopening GT."""

    context_root = Path(context_dir).resolve()
    targets_root = Path(targets_dir).resolve()
    output = Path(output_path).resolve(strict=False)
    preflight_h2_output_paths(
        output,
        output.with_suffix(output.suffix + ".tmp"),
        input_paths=[context_root, targets_root],
    )
    context = _load_json(
        context_root / "feature_metadata.json", "H2 smoke context metadata"
    )
    targets = _load_json(
        targets_root / "target_metadata.json", "H2 smoke target metadata"
    )
    if (
        context.get("schema_version") != "puma_nuclei_tissue_context_v1"
        or context.get("fold") != 0
        or context.get("track") != 1
        or targets.get("schema_version") != H2_DEV_TARGET_SCHEMA
        or targets.get("confirmation_ground_truth_opened") is not False
        or targets.get("model_input_allowed") is not False
        or targets.get("oof_context_manifest_allowed") is not False
    ):
        raise ValueError("H2 smoke cache schema/leakage flags mismatch")
    if not same_path(str(targets.get("context_path", "")), context_root):
        raise ValueError("H2 smoke target/context path mismatch")
    if targets.get("context_sha256") != sha256_path(context_root):
        raise ValueError("H2 smoke target/context hash mismatch")
    requested = [str(value) for value in sample_ids]
    target_ids = targets.get("sample_ids")
    if (
        len(requested) != 4
        or len(set(requested)) != 4
        or not isinstance(target_ids, list)
        or not set(requested).issubset(set(target_ids))
    ):
        raise ValueError("H2 smoke samples are not four development ROIs")
    target_files = targets.get("files")
    context_files = context.get("files")
    if not isinstance(target_files, dict) or not isinstance(context_files, dict):
        raise ValueError("H2 smoke cache file evidence is invalid")
    for sample_id in requested:
        target_evidence = target_files.get(sample_id)
        context_evidence = context_files.get(sample_id)
        target_path = targets_root / f"{sample_id}_targets.npz"
        context_path = context_root / f"{sample_id}_nuclei_context_features.npz"
        if (
            not isinstance(target_evidence, dict)
            or set(target_evidence) != {"path", "sha256", "rows"}
            or not same_path(str(target_evidence["path"]), target_path)
            or target_evidence["sha256"] != sha256_path(target_path)
        ):
            raise ValueError("H2 smoke target NPZ evidence mismatch")
        if (
            not isinstance(context_evidence, dict)
            or set(context_evidence) != {"path", "sha256", "rows", "arrays"}
            or not same_path(str(context_evidence["path"]), context_path)
            or context_evidence["sha256"] != sha256_path(context_path)
        ):
            raise ValueError("H2 smoke context NPZ evidence mismatch")
        with np.load(target_path, allow_pickle=False) as target_archive:
            target_rows = len(target_archive["polygon_index"])
        with np.load(context_path, allow_pickle=False) as context_archive:
            context_rows = len(context_archive["polygon_index"])
        if (
            target_rows != target_evidence["rows"]
            or context_rows != context_evidence["rows"]
            or target_rows != context_rows
        ):
            raise ValueError("H2 smoke cache row evidence mismatch")
    return context, targets


def _development_gate_from_reports(
    reports: Mapping[str, object], classes: Sequence[str]
) -> dict[str, object]:
    base = reports["BASE"]["official_per_roi"]
    hard = reports["N_H"]["official_per_roi"]
    full = reports["N_U_M"]["official_per_roi"]
    values: dict[str, object] = {
        "delta_macro_vs_base": float(full["macro_f1"] - base["macro_f1"]),
        "delta_macro_vs_hard": float(full["macro_f1"] - hard["macro_f1"]),
        "delta_mean_roi_micro_vs_base": float(
            full["mean_roi_micro_f1"] - base["mean_roi_micro_f1"]
        ),
        "per_class_delta_vs_base": {
            label: float(
                full["f1_per_class"][label] - base["f1_per_class"][label]
            )
            for label in classes
        },
    }
    values["confirmation_allowed"] = bool(
        values["delta_macro_vs_base"] >= 0.005
        and values["delta_macro_vs_hard"] >= 0.002
        and values["delta_mean_roi_micro_vs_base"] >= 0.0
        and min(values["per_class_delta_vs_base"].values()) >= -0.010
    )
    return values


def _nuclei_payload(objects: Sequence[PolygonObject]) -> dict[str, object]:
    return {
        "type": "Multiple polygons",
        "polygons": [
            {
                "name": obj.label,
                "score": float(obj.score),
                "path_points": [
                    [float(x), float(y), 0.0] for x, y in obj.points
                ],
            }
            for obj in objects
        ],
    }


def _recompute_h2_selected_report(
    *,
    sample_ids: Sequence[str],
    ground_truth_paths: Mapping[str, str | Path],
    predictions: Mapping[str, Sequence[PolygonObject]],
    exact_reference_coverage: Mapping[str, object],
) -> dict[str, object]:
    classes = ["nuclei_tumor", "nuclei_lymphocyte", "nuclei_other"]
    roi_results: list[dict[str, object]] = []
    confusion = np.zeros((3, 3), dtype=np.int64)
    for sample_id in sample_ids:
        ground_truth = read_geojson(ground_truth_paths[sample_id], collapse_track=1)
        predicted = list(predictions[sample_id])
        roi_results.append(
            evaluate_nuclei_payload(
                track=1,
                sample_id=sample_id,
                ground_truth_payload=_nuclei_payload(ground_truth),
                prediction_payload=_nuclei_payload(predicted),
                exact_reference_coverage=dict(exact_reference_coverage),
            )
        )
        confusion += confusion_matrix_by_centroid(
            ground_truth,
            predicted,
            classes,
            distance_threshold=15.0,
        )
    report = aggregate_nuclei_report_results(roi_results, classes)
    return {
        **report,
        "samples": len(sample_ids),
        "sample_ids": list(sample_ids),
        "per_sample": [
            {
                "sample_id": item["sample_id"],
                "counts": item["counts"],
                "scores": item["scores"],
            }
            for item in roi_results
        ],
        "confusion_matrix": confusion.tolist(),
    }


def _recompute_h2_sweep_summary_local(
    *,
    sample_ids: Sequence[str],
    ground_truth_features: Mapping[str, Sequence[Mapping[str, object]]],
    predictions: Mapping[str, Sequence[PolygonObject]],
) -> dict[str, float]:
    """Independent pinned-local replay; producer already proves upstream parity."""

    classes = ["nuclei_tumor", "nuclei_lymphocyte", "nuclei_other"]
    roi_results: list[dict[str, object]] = []
    for sample_id in sample_ids:
        ground_truth = list(ground_truth_features[sample_id])
        predicted = _features(
            _nuclei_payload(predictions[sample_id]), f"{sample_id}_pred.json"
        )
        trace = _pinned_match_trace(ground_truth, predicted)
        true_positive = Counter(
            str(ground_truth[item["gt_index"]]["category"])
            for item in trace["matches"]
        )
        ground_truth_count = Counter(
            str(item["category"]) for item in ground_truth
        )
        prediction_count = Counter(str(item["category"]) for item in predicted)
        counts = {
            label: {
                "TP": int(true_positive[label]),
                "FP": int(prediction_count[label] - true_positive[label]),
                "FN": int(ground_truth_count[label] - true_positive[label]),
            }
            for label in classes
        }
        observed = set(ground_truth_count) | set(prediction_count)
        roi_results.append(
            {
                "sample_id": sample_id,
                "counts": counts,
                "scores": _scores_from_counts(counts, classes),
                "active_classes": [label for label in classes if label in observed],
            }
        )
    report = aggregate_nuclei_report_results(roi_results, classes)
    return {
        "macro_f1": float(report["official_per_roi"]["macro_f1"]),
        "other_f1": float(
            report["official_per_roi"]["f1_per_class"]["nuclei_other"]
        ),
        "mean_roi_micro_f1": float(
            report["official_per_roi"]["mean_roi_micro_f1"]
        ),
        "aggregate_micro_f1": float(
            report["aggregate_counts"]["micro"]["f1"]
        ),
    }


def validate_h2_selection_artifact(
    selection_dir: str | Path,
    *,
    declared_selection_dir: str | Path | None = None,
    validate_inputs_live: bool = True,
    deep_replay: bool = True,
) -> dict[str, object]:
    """Validate a frozen, confirmation-blind H2 inner-OOF selection artifact."""

    root = Path(selection_dir)
    declared = (
        root.resolve(strict=False)
        if declared_selection_dir is None
        else Path(declared_selection_dir).resolve(strict=False)
    )
    metadata_path = root / "selection_metadata.json"
    freeze_path = root / "freeze_manifest.json"
    reports_path = root / "selected_reports.json"
    sweep_path = root / "inner_oof_sweep.csv"
    required_files = {path.name for path in (metadata_path, freeze_path, reports_path, sweep_path)}
    required_dirs = {
        "inner_oof_probabilities",
        "models",
        "provenance",
        "selected_predictions",
    }
    if (
        not root.is_dir()
        or {path.name for path in root.iterdir() if path.is_file()} != required_files
        or {path.name for path in root.iterdir() if path.is_dir()} != required_dirs
    ):
        raise ValueError("H2 selection artifact is not closed-world")
    metadata = _load_json(metadata_path, "H2 selection metadata")
    freeze = _load_json(freeze_path, "H2 freeze manifest")
    reports_payload = _load_json(reports_path, "H2 selected reports")
    expected_metadata = {
        "schema_version": H2_SELECTION_SCHEMA,
        "score_scope": "fold0_nested_confirmation",
        "experimental_role": "inner_oof_selection",
        "fold": 0,
        "track": 1,
        "confirmation_ground_truth_opened": False,
        "confirmation_consumed": False,
        "input_validation_completed_before_fit": True,
        "input_hashes_unchanged": True,
    }
    for field, value in expected_metadata.items():
        if metadata.get(field) != value:
            raise ValueError(f"H2 selection metadata {field} mismatch")
    execution = metadata.get("execution")
    if (
        not isinstance(execution, dict)
        or execution.get("device") != "cpu"
        or execution.get("gpu_name") is not None
        or execution.get("peak_cuda_memory_mb") != 0.0
        or execution.get("seed") != 2026
        or not isinstance(execution.get("python_version"), str)
        or not isinstance(execution.get("sklearn_version"), str)
        or not isinstance(metadata.get("runtime_seconds"), (int, float))
        or float(metadata["runtime_seconds"]) < 0.0
        or metadata.get("runtime_scope")
        != "producer_before_deep_artifact_validation"
    ):
        raise ValueError("H2 selection execution evidence mismatch")
    sample_ids = metadata.get("sample_ids")
    inner_folds = metadata.get("inner_fold_by_sample")
    if (
        not isinstance(sample_ids, list)
        or len(sample_ids) != 28
        or len(set(sample_ids)) != 28
        or not isinstance(inner_folds, dict)
        or set(inner_folds) != set(sample_ids)
        or set(inner_folds.values()) != {0, 1, 2, 3}
    ):
        raise ValueError("H2 selection sample/inner-fold coverage mismatch")
    targets_root = Path(str(metadata.get("targets_path", "")))
    context_root = Path(str(metadata.get("context_path", "")))
    if metadata.get("targets_sha256") != sha256_path(targets_root):
        raise ValueError("H2 selection target artifact hash mismatch")
    if metadata.get("context_sha256") != sha256_path(context_root):
        raise ValueError("H2 selection context artifact hash mismatch")
    if metadata.get("target_metadata_sha256") != sha256_path(
        targets_root / "target_metadata.json"
    ):
        raise ValueError("H2 selection target metadata hash mismatch")
    target_metadata = (
        validate_h2_dev_target_artifact(targets_root)
        if validate_inputs_live
        else _load_json(targets_root / "target_metadata.json", "bound H2 targets")
    )
    if target_metadata.get("sample_ids") != sample_ids:
        raise ValueError("H2 selection/target sample IDs mismatch")
    prepare_root = Path(str(target_metadata["prepare_path"]))
    prepare_metadata = _load_json(
        prepare_root / "prepare_metadata.json", "bound H2 prepare metadata"
    )
    split_path = Path(str(prepare_metadata["split_manifest_path"]))
    split = _load_json(split_path, "bound H2 nested split")
    source_sample_ids = split.get("source_sample_ids")
    if not isinstance(source_sample_ids, list):
        raise ValueError("H2 selection split source sample IDs are invalid")
    expected_split_rows = build_nested_split(source_sample_ids)
    if split.get("rows") != expected_split_rows:
        raise ValueError("H2 selection split differs from immutable hashing contract")
    expected_inner_folds = {
        str(row["sample_id"]): int(row["inner_fold"])
        for row in expected_split_rows
        if row["role"] == "development"
    }
    if sample_ids != list(expected_inner_folds) or inner_folds != expected_inner_folds:
        raise ValueError("H2 selection inner folds differ from prepared split")
    bound_paths = {
        "context": context_root,
        "targets": targets_root,
        "prepare": prepare_root,
        "base_prediction": Path(str(target_metadata["base_prediction_path"])),
        "fold_manifest": Path(str(target_metadata["fold_manifest_path"])),
        **{
            f"development_gt/{sample_id}": Path(str(evidence["path"]))
            for sample_id, evidence in target_metadata["ground_truth_inputs"].items()
        },
    }
    hashes = metadata.get("bound_input_hashes")
    if not isinstance(hashes, dict) or set(hashes) != set(bound_paths):
        raise ValueError("H2 selection bound input evidence mismatch")
    for logical, path in bound_paths.items():
        if hashes[logical] != sha256_path(path):
            raise ValueError(f"H2 selection bound input changed: {logical}")
    for field, physical in (
        ("sweep_path", sweep_path),
        ("selected_reports_path", reports_path),
        ("freeze_manifest_path", freeze_path),
    ):
        if not same_path(str(metadata.get(field, "")), declared / physical.name):
            raise ValueError(f"H2 selection {field} mismatch")
        if metadata.get(field.replace("_path", "_sha256")) != sha256_path(physical):
            raise ValueError(f"H2 selection {field} hash mismatch")
    probability_files = metadata.get("probability_files")
    expected_probability_keys = {
        f"{variant}/{sample_id}" for variant in H2_VARIANTS for sample_id in sample_ids
    }
    if not isinstance(probability_files, dict) or set(probability_files) != expected_probability_keys:
        raise ValueError("H2 selection OOF probability coverage mismatch")
    probability_root = root / "inner_oof_probabilities"
    expected_probability_paths = {
        probability_root / variant / f"{sample_id}.npz"
        for variant in H2_VARIANTS
        for sample_id in sample_ids
    }
    if (
        {path for path in probability_root.rglob("*") if path.is_file()}
        != expected_probability_paths
        or {path for path in probability_root.rglob("*") if path.is_dir()}
        != {probability_root / variant for variant in H2_VARIANTS}
    ):
        raise ValueError("H2 selection OOF probability tree is not closed-world")
    context_files = _load_json(
        context_root / "feature_metadata.json", "bound context metadata"
    )["files"]
    cached_probabilities: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for key, evidence in probability_files.items():
        variant, sample_id = key.split("/", 1)
        path = root / "inner_oof_probabilities" / variant / f"{sample_id}.npz"
        rows = int(context_files[sample_id]["rows"])
        if (
            not isinstance(evidence, dict)
            or set(evidence) != {"path", "sha256", "rows"}
            or not same_path(str(evidence["path"]), declared / "inner_oof_probabilities" / variant / path.name)
            or evidence["sha256"] != sha256_path(path)
            or evidence["rows"] != rows
        ):
            raise ValueError("H2 selection OOF probability evidence mismatch")
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != {"keep_probability", "class_probability"}:
                raise ValueError("H2 selection OOF probability arrays mismatch")
            keep = np.asarray(archive["keep_probability"])
            classes = np.asarray(archive["class_probability"])
        if (
            keep.shape != (rows,)
            or classes.shape != (rows, 3)
            or not np.isfinite(keep).all()
            or not np.isfinite(classes).all()
            or np.any(keep < 0)
            or np.any(keep > 1)
            or not np.allclose(classes.sum(axis=1), 1.0, atol=1e-5)
        ):
            raise ValueError("H2 selection OOF probabilities are invalid")
        cached_probabilities[key] = (keep, classes)
    model_files = metadata.get("model_files")
    if not isinstance(model_files, dict) or set(model_files) != set(H2_VARIANTS):
        raise ValueError("H2 selection model coverage mismatch")
    model_root = root / "models"
    if (
        {path for path in model_root.rglob("*") if path.is_file()}
        != {model_root / f"{variant}.json" for variant in H2_VARIANTS}
        or any(path.is_dir() for path in model_root.rglob("*"))
    ):
        raise ValueError("H2 selection model tree is not closed-world")
    feature_names = freeze.get("feature_names")
    if not isinstance(feature_names, dict) or set(feature_names) != set(H2_VARIANTS):
        raise ValueError("H2 selection feature-name coverage mismatch")
    frozen_models: dict[str, dict[str, object]] = {}
    for variant, evidence in model_files.items():
        path = root / "models" / f"{variant}.json"
        if (
            not isinstance(evidence, dict)
            or set(evidence) != {"path", "sha256"}
            or not same_path(str(evidence["path"]), declared / "models" / path.name)
            or evidence["sha256"] != sha256_path(path)
        ):
            raise ValueError("H2 selection model evidence mismatch")
        model = _load_json(path, "H2 frozen model")
        frozen_models[variant] = model
        sample_id = sample_ids[0]
        with np.load(
            context_root / f"{sample_id}_nuclei_context_features.npz",
            allow_pickle=False,
        ) as archive:
            arrays = {name: np.asarray(archive[name]) for name in archive.files}
        matrix, names = feature_matrix(arrays, variant)
        if names != feature_names[variant]:
            raise ValueError("H2 selection frozen feature names mismatch")
        predict_two_head_logistic(model, matrix, feature_names=names)
    cached_context: dict[str, dict[str, np.ndarray]] = {}
    cached_targets: dict[str, dict[str, np.ndarray]] = {}
    for sample_id in sample_ids:
        with np.load(
            context_root / f"{sample_id}_nuclei_context_features.npz",
            allow_pickle=False,
        ) as archive:
            cached_context[sample_id] = {
                name: np.asarray(archive[name]) for name in archive.files
            }
        with np.load(
            targets_root / f"{sample_id}_targets.npz", allow_pickle=False
        ) as archive:
            cached_targets[sample_id] = {
                name: np.asarray(archive[name]) for name in archive.files
            }
    for variant in H2_VARIANTS:
        expected_names = feature_names[variant]
        for inner_fold in range(4):
            train_ids = [
                sample_id
                for sample_id in sample_ids
                if inner_folds[sample_id] != inner_fold
            ]
            valid_ids = [
                sample_id
                for sample_id in sample_ids
                if inner_folds[sample_id] == inner_fold
            ]
            train_features: list[np.ndarray] = []
            train_keep: list[np.ndarray] = []
            train_classes: list[np.ndarray] = []
            for sample_id in train_ids:
                matrix, names = feature_matrix(cached_context[sample_id], variant)
                if names != expected_names:
                    raise ValueError("H2 selection refit feature order mismatch")
                train_features.append(matrix)
                train_keep.append(cached_targets[sample_id]["keep_target"])
                train_classes.append(cached_targets[sample_id]["class_target"])
            refit = fit_two_head_logistic(
                np.concatenate(train_features),
                feature_names=expected_names,
                keep_target=np.concatenate(train_keep),
                class_target=np.concatenate(train_classes),
            )
            for sample_id in valid_ids:
                matrix, names = feature_matrix(cached_context[sample_id], variant)
                observed_keep, observed_class = cached_probabilities[
                    f"{variant}/{sample_id}"
                ]
                expected_keep, expected_class = predict_two_head_logistic(
                    refit, matrix, feature_names=names
                )
                if not np.array_equal(observed_keep, expected_keep) or not np.array_equal(
                    observed_class, expected_class
                ):
                    raise ValueError(
                        "H2 selection OOF probabilities differ from exact inner-fold refit"
                    )
        full_features: list[np.ndarray] = []
        full_keep: list[np.ndarray] = []
        full_classes: list[np.ndarray] = []
        for sample_id in sample_ids:
            matrix, names = feature_matrix(cached_context[sample_id], variant)
            if names != expected_names:
                raise ValueError("H2 selection full-refit feature order mismatch")
            full_features.append(matrix)
            full_keep.append(cached_targets[sample_id]["keep_target"])
            full_classes.append(cached_targets[sample_id]["class_target"])
        expected_full_model = fit_two_head_logistic(
            np.concatenate(full_features),
            feature_names=expected_names,
            keep_target=np.concatenate(full_keep),
            class_target=np.concatenate(full_classes),
        )
        if frozen_models[variant] != expected_full_model:
            raise ValueError("H2 frozen model differs from exact development refit")
    prediction_files = metadata.get("selected_prediction_files")
    expected_prediction_keys = {
        f"{variant}/{sample_id}"
        for variant in ("BASE", *H2_VARIANTS)
        for sample_id in sample_ids
    }
    if not isinstance(prediction_files, dict) or set(prediction_files) != expected_prediction_keys:
        raise ValueError("H2 selection prediction coverage mismatch")
    prediction_root = root / "selected_predictions"
    prediction_variants = ("BASE", *H2_VARIANTS)
    expected_prediction_paths = {
        prediction_root / variant / f"{sample_id}_nuclei.json"
        for variant in prediction_variants
        for sample_id in sample_ids
    }
    if (
        {path for path in prediction_root.rglob("*") if path.is_file()}
        != expected_prediction_paths
        or {path for path in prediction_root.rglob("*") if path.is_dir()}
        != {prediction_root / variant for variant in prediction_variants}
    ):
        raise ValueError("H2 selection prediction tree is not closed-world")
    base_root = Path(str(target_metadata["base_prediction_path"]))
    source_by_sample = {
        sample_id: read_multiple_polygons(base_root / f"{sample_id}_nuclei.json")
        for sample_id in sample_ids
    }
    cached_predictions: dict[str, list[PolygonObject]] = {}
    for key, evidence in prediction_files.items():
        variant, sample_id = key.split("/", 1)
        path = root / "selected_predictions" / variant / f"{sample_id}_nuclei.json"
        if (
            not isinstance(evidence, dict)
            or set(evidence) != {"path", "sha256", "objects"}
            or not same_path(str(evidence["path"]), declared / "selected_predictions" / variant / path.name)
            or evidence["sha256"] != sha256_path(path)
        ):
            raise ValueError("H2 selection prediction evidence mismatch")
        observed = read_multiple_polygons(path)
        source = source_by_sample[sample_id]
        cached_predictions[key] = observed
        if evidence["objects"] != len(observed):
            raise ValueError("H2 selection prediction object count mismatch")
        source_cursor = 0
        for obj in observed:
            while source_cursor < len(source) and (
                source[source_cursor].points != obj.points
                or source[source_cursor].score != obj.score
            ):
                source_cursor += 1
            if source_cursor >= len(source) or obj.label not in {
                "nuclei_tumor",
                "nuclei_lymphocyte",
                "nuclei_other",
            }:
                raise ValueError("H2 selection prediction is not a source subsequence")
            if variant == "BASE" and obj.label != source[source_cursor].label:
                raise ValueError("H2 selection BASE labels changed")
            source_cursor += 1
        if variant == "BASE" and len(observed) != len(source):
            raise ValueError("H2 selection BASE object count changed")
        if variant == "BASE" and observed != source:
            raise ValueError("H2 selection BASE prediction changed")
    if (
        reports_payload.get("schema_version") != "puma_h2_inner_oof_reports_v1"
        or reports_payload.get("score_scope") != "fold0_nested_development_inner_oof"
        or reports_payload.get("sample_ids") != sample_ids
        or reports_payload.get("class_order")
        != ["nuclei_tumor", "nuclei_lymphocyte", "nuclei_other"]
        or reports_payload.get("base_prediction_id")
        != "nuclei_composite_track1_fold0_sampler_shuffle_full"
        or not isinstance(reports_payload.get("reports"), dict)
        or set(reports_payload["reports"]) != {"BASE", *H2_VARIANTS}
    ):
        raise ValueError("H2 selected report identity mismatch")
    reports = reports_payload["reports"]
    if freeze.get("schema_version") != H2_FREEZE_SCHEMA or freeze.get(
        "confirmation_ground_truth_opened"
    ) is not False or freeze.get("confirmation_consumed") is not False:
        raise ValueError("H2 freeze confirmation boundary mismatch")
    if freeze.get("grid") != H2_GATE_GRID:
        raise ValueError("H2 freeze grid mismatch")
    if (
        freeze.get("score_scope") != "fold0_nested_confirmation"
        or freeze.get("base_prediction_id")
        != "nuclei_composite_track1_fold0_sampler_shuffle_full"
        or freeze.get("fixed_model")
        != {
            "C": 1.0,
            "class_weight": "balanced",
            "solver": "lbfgs",
            "tol": 0.0001,
            "max_iter": 5000,
            "seed": 2026,
        }
        or not same_path(str(freeze.get("context_path", "")), context_root)
        or freeze.get("context_sha256") != sha256_path(context_root)
        or not same_path(str(freeze.get("targets_path", "")), targets_root)
        or freeze.get("targets_sha256") != sha256_path(targets_root)
    ):
        raise ValueError("H2 freeze model/input binding mismatch")
    if freeze.get("parameter_order") != list(H2_GATE_PARAMETER_ORDER):
        raise ValueError("H2 freeze parameter order mismatch")
    if freeze.get("model_files") != model_files:
        raise ValueError("H2 freeze model evidence mismatch")
    if freeze.get("selected_reports_sha256") != sha256_path(reports_path):
        raise ValueError("H2 freeze selected report hash mismatch")
    expected_gate = _development_gate_from_reports(
        reports, ["nuclei_tumor", "nuclei_lymphocyte", "nuclei_other"]
    )
    if freeze.get("development_gate") != expected_gate or freeze.get(
        "confirmation_allowed"
    ) != expected_gate["confirmation_allowed"]:
        raise ValueError("H2 freeze development gate mismatch")
    selected = freeze.get("selected_variants")
    if not isinstance(selected, dict) or set(selected) != set(H2_VARIANTS):
        raise ValueError("H2 freeze selected variant coverage mismatch")
    sweep = pd.read_csv(sweep_path)
    expected_sweep_columns = {
        "variant",
        *H2_GATE_PARAMETER_ORDER,
        "macro_f1",
        "other_f1",
        "mean_roi_micro_f1",
        "aggregate_micro_f1",
        "relabel_count",
        "drop_count",
    }
    if set(sweep.columns) != expected_sweep_columns or len(sweep) != 486:
        raise ValueError("H2 selection sweep schema/size mismatch")
    parameter_rows = sweep[["variant", *H2_GATE_PARAMETER_ORDER]]
    if parameter_rows.duplicated().any():
        raise ValueError("H2 selection sweep contains duplicate grid rows")
    ground_truth_paths = {
        sample_id: evidence["path"]
        for sample_id, evidence in target_metadata["ground_truth_inputs"].items()
    }
    ground_truth_features = {
        sample_id: _features(
            _nuclei_payload(
                read_geojson(ground_truth_paths[sample_id], collapse_track=1)
            ),
            f"{sample_id}_gt.json",
        )
        for sample_id in sample_ids
    }
    for variant in H2_VARIANTS:
        expected_rows = 162 if variant in {"N_U", "N_U_M"} else 54
        variant_sweep = sweep[sweep["variant"] == variant]
        if len(variant_sweep) != expected_rows:
            raise ValueError("H2 selection sweep variant coverage mismatch")
        tissue_values = (
            H2_GATE_GRID["tissue_entropy_max"]
            if variant in {"N_U", "N_U_M"}
            else [1.0]
        )
        expected_grid = {
            tuple(float(value) for value in row)
            for row in itertools.product(
                H2_GATE_GRID["residual_lambda"],
                H2_GATE_GRID["nuclei_entropy_min"],
                tissue_values,
                H2_GATE_GRID["proposal_margin_min"],
                H2_GATE_GRID["keep_threshold"],
            )
        }
        observed_grid = {
            tuple(float(row[field]) for field in H2_GATE_PARAMETER_ORDER)
            for row in variant_sweep.to_dict(orient="records")
        }
        if observed_grid != expected_grid:
            raise ValueError("H2 selection sweep differs from exact Cartesian grid")
        if deep_replay:
            for row in variant_sweep.to_dict(orient="records"):
                parameters_for_row = {
                    name: float(row[name]) for name in H2_GATE_PARAMETER_ORDER
                }
                predictions_for_row: dict[str, list[PolygonObject]] = {}
                relabel_count = 0
                drop_count = 0
                for sample_id in sample_ids:
                    arrays = cached_context[sample_id]
                    keep_probability, class_probability = cached_probabilities[
                        f"{variant}/{sample_id}"
                    ]
                    decision = apply_two_head_residual(
                        source_label_index=arrays["source_label_index"],
                        base_posterior=arrays["nuclei_posterior"],
                        nuclei_entropy=arrays["nuclei_entropy"],
                        tissue_entropy=arrays["tissue_entropy"],
                        model_class_probability=class_probability,
                        keep_probability=keep_probability,
                        **parameters_for_row,
                    )
                    source = source_by_sample[sample_id]
                    predictions_for_row[sample_id] = [
                        PolygonObject(
                            label=(
                                "nuclei_tumor",
                                "nuclei_lymphocyte",
                                "nuclei_other",
                            )[int(decision["label_index"][index])],
                            points=list(obj.points),
                            score=float(obj.score),
                            object_id=obj.object_id,
                        )
                        for index, obj in enumerate(source)
                        if bool(decision["keep_mask"][index])
                    ]
                    relabel_count += int(decision["relabel_count"])
                    drop_count += int(decision["drop_count"])
                replayed = _recompute_h2_sweep_summary_local(
                    sample_ids=sample_ids,
                    ground_truth_features=ground_truth_features,
                    predictions=predictions_for_row,
                )
                if any(
                    not np.isclose(
                        float(row[field]),
                        replayed[field],
                        rtol=0.0,
                        atol=1e-12,
                    )
                    for field in (
                        "macro_f1",
                        "other_f1",
                        "mean_roi_micro_f1",
                        "aggregate_micro_f1",
                    )
                ) or int(row["relabel_count"]) != relabel_count or int(
                    row["drop_count"]
                ) != drop_count:
                    raise ValueError(
                        "H2 sweep row differs from independent pinned-local replay"
                    )
        selected_entry = selected[variant]
        if not isinstance(selected_entry, dict) or set(selected_entry) != {
            "parameters",
            "summary",
        }:
            raise ValueError("H2 selected entry schema mismatch")
        parameters = selected_entry.get("parameters")
        if not isinstance(parameters, dict) or set(parameters) != set(
            H2_GATE_PARAMETER_ORDER
        ):
            raise ValueError("H2 selected parameter schema mismatch")
        mask = sweep["variant"] == variant
        for field in H2_GATE_PARAMETER_ORDER:
            mask &= np.isclose(sweep[field], float(parameters[field]))
        if int(mask.sum()) != 1:
            raise ValueError("H2 selected parameters are absent from sweep")
        candidate_rows = variant_sweep[
            [
                *H2_GATE_PARAMETER_ORDER,
                "macro_f1",
                "other_f1",
                "mean_roi_micro_f1",
            ]
        ].to_dict(orient="records")
        expected_choice = select_gate_candidate(
            candidate_rows,
            base_mean_roi_micro_f1=float(
                reports["BASE"]["official_per_roi"]["mean_roi_micro_f1"]
            ),
        )
        if any(
            not np.isclose(float(parameters[field]), float(expected_choice[field]))
            for field in H2_GATE_PARAMETER_ORDER
        ):
            raise ValueError("H2 selected parameters violate deterministic selection")
        selected_report = reports[variant]
        expected_summary = {
            "macro_f1": float(selected_report["official_per_roi"]["macro_f1"]),
            "other_f1": float(
                selected_report["official_per_roi"]["f1_per_class"][
                    "nuclei_other"
                ]
            ),
            "mean_roi_micro_f1": float(
                selected_report["official_per_roi"]["mean_roi_micro_f1"]
            ),
            "aggregate_micro_f1": float(
                selected_report["aggregate_counts"]["micro"]["f1"]
            ),
        }
        if selected_entry.get("summary") != expected_summary:
            raise ValueError("H2 selected summary/report mismatch")
    recomputed_stats: dict[str, dict[str, int]] = {}
    for variant in H2_VARIANTS:
        parameters = selected[variant]["parameters"]
        relabel_count = 0
        drop_count = 0
        for sample_id in sample_ids:
            arrays = cached_context[sample_id]
            keep_probability, class_probability = cached_probabilities[
                f"{variant}/{sample_id}"
            ]
            decision = apply_two_head_residual(
                source_label_index=arrays["source_label_index"],
                base_posterior=arrays["nuclei_posterior"],
                nuclei_entropy=arrays["nuclei_entropy"],
                tissue_entropy=arrays["tissue_entropy"],
                model_class_probability=class_probability,
                keep_probability=keep_probability,
                **{
                    name: float(parameters[name])
                    for name in H2_GATE_PARAMETER_ORDER
                },
            )
            source = source_by_sample[sample_id]
            expected_objects = [
                PolygonObject(
                    label=(
                        "nuclei_tumor",
                        "nuclei_lymphocyte",
                        "nuclei_other",
                    )[int(decision["label_index"][index])],
                    points=list(obj.points),
                    score=float(obj.score),
                    object_id=obj.object_id,
                )
                for index, obj in enumerate(source)
                if bool(decision["keep_mask"][index])
            ]
            if cached_predictions[f"{variant}/{sample_id}"] != expected_objects:
                raise ValueError(
                    "H2 selected prediction differs from frozen OOF gate decision"
                )
            relabel_count += int(decision["relabel_count"])
            drop_count += int(decision["drop_count"])
        recomputed_stats[variant] = {
            "relabel_count": relabel_count,
            "drop_count": drop_count,
        }
    if reports_payload.get("selection_stats") != recomputed_stats:
        raise ValueError("H2 selection statistics differ from frozen gate decisions")
    evaluator = get_evaluator_spec("nuclei", track=1)
    evaluator_identity = {
        "evaluator_revision": evaluator.evaluator_revision,
        "metric_schema_version": evaluator.metric_schema_version,
        "upstream_repository_url": evaluator.repository_url,
        "upstream_commit": evaluator.upstream_commit,
        "evaluator_source_sha256": evaluator.source_sha256,
    }
    if any(reports_payload.get(field) != value for field, value in evaluator_identity.items()):
        raise ValueError("H2 selected reports evaluator identity mismatch")
    exact_reference_coverage = dict(
        load_exact_reference_coverage(Path(__file__).resolve().parents[2], 1)
    )
    if reports_payload.get("exact_reference_coverage") != exact_reference_coverage:
        raise ValueError("H2 selected reports exact-reference coverage mismatch")
    if deep_replay:
        for variant in ("BASE", *H2_VARIANTS):
            recomputed_report = _recompute_h2_selected_report(
                sample_ids=sample_ids,
                ground_truth_paths=ground_truth_paths,
                predictions={
                    sample_id: cached_predictions[f"{variant}/{sample_id}"]
                    for sample_id in sample_ids
                },
                exact_reference_coverage=exact_reference_coverage,
            )
            if canonical_sha256(reports[variant]) != canonical_sha256(recomputed_report):
                raise ValueError("H2 selected report differs from pinned evaluator replay")
    provenance = metadata.get("code_provenance_root")
    if not isinstance(provenance, str):
        raise ValueError("H2 selection provenance root is invalid")
    declared_code = Path(provenance).resolve(strict=False)
    try:
        relative = declared_code.relative_to(declared)
    except ValueError as exc:
        raise ValueError("H2 selection provenance layout mismatch") from exc
    _validate_snapshot_manifest(
        metadata.get("code_manifest"),
        metadata.get("code_fingerprint"),
        required_logical_paths=H2_SELECTION_CODE_SOURCES,
        declared_root=declared_code,
        physical_root=root / relative,
    )
    return metadata


def preflight_h2_output_paths(
    output: str | Path,
    temporary: str | Path,
    *,
    input_paths: Sequence[str | Path],
) -> None:
    """Reject output layouts that could mutate or absorb a bound input."""

    candidates = (Path(output).resolve(strict=False), Path(temporary).resolve(strict=False))
    if same_path(candidates[0], candidates[1]):
        raise ValueError("H2 output and temporary paths must differ")
    for candidate in candidates:
        for source_value in input_paths:
            source = Path(source_value).resolve(strict=False)
            if is_path_within(candidate, source) or is_path_within(source, candidate):
                raise ValueError("H2 output path overlaps a bound input")


def expected_snapshot_directories(
    files: Sequence[str | Path], root: str | Path
) -> set[Path]:
    """Return exactly the parent directories implied by manifest files."""

    root_path = Path(root).resolve(strict=False)
    expected: set[Path] = set()
    for file_value in files:
        parent = Path(file_value).resolve(strict=False).parent
        while parent != root_path:
            try:
                parent.relative_to(root_path)
            except ValueError as exc:
                raise ValueError("snapshot file escaped the provenance root") from exc
            expected.add(parent)
            parent = parent.parent
    return expected


def _load_json(path: Path, label: str) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is invalid JSON") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def validate_h2_prepare_artifact(
    prepare_dir: str | Path,
    *,
    declared_prepare_dir: str | Path | None = None,
) -> dict[str, object]:
    """Validate the closed-world, label-blind H2 split artifact."""

    root = Path(prepare_dir)
    declared = (
        root.resolve(strict=False)
        if declared_prepare_dir is None
        else Path(declared_prepare_dir).resolve(strict=False)
    )
    metadata_path = root / "prepare_metadata.json"
    split_path = root / "split_manifest.json"
    split_csv = root / "split_manifest.csv"
    if not root.is_dir() or not all(path.is_file() for path in (metadata_path, split_path, split_csv)):
        raise ValueError("H2 prepare artifact is incomplete")
    if {path.name for path in root.iterdir() if path.is_file()} != {
        "prepare_metadata.json",
        "split_manifest.csv",
        "split_manifest.json",
    } or {path.name for path in root.iterdir() if path.is_dir()} != {"provenance"}:
        raise ValueError("H2 prepare artifact contains extra or missing content")
    metadata = _load_json(metadata_path, "H2 prepare metadata")
    split = _load_json(split_path, "H2 split manifest")
    expected_metadata = {
        "schema_version": H2_PREPARE_SCHEMA,
        "score_scope": "fold0_nested_confirmation",
        "experimental_role": "label_blind_split_preparation",
        "ground_truth_nuclei_opened": False,
        "fold": 0,
        "track": 1,
        "samples": 42,
        "development_samples": 28,
        "confirmation_samples": 14,
    }
    for field, value in expected_metadata.items():
        if metadata.get(field) != value:
            raise ValueError(f"H2 prepare metadata {field} mismatch")
    sample_ids = split.get("source_sample_ids")
    if not isinstance(sample_ids, list) or any(not isinstance(value, str) for value in sample_ids):
        raise ValueError("H2 split source sample IDs are invalid")
    rows = build_nested_split(sample_ids)
    expected_split = {
        "schema_version": H2_SPLIT_SCHEMA,
        "salt": H2_SPLIT_SALT,
        "digest_formula": "SHA256(UTF8(salt + NUL + sample_id))",
        "inner_digest_formula": "SHA256(UTF8(salt + NUL + inner + NUL + sample_id))",
        "stratum_formula": "sample_id_prefix_v1",
        "development_per_stratum": 14,
        "confirmation_per_stratum": 7,
        "inner_folds": 4,
        "source_sample_ids": sorted(sample_ids),
        "source_sample_ids_sha256": canonical_sha256(
            {"schema_version": H2_SPLIT_SCHEMA, "sample_ids": sorted(sample_ids)}
        ),
        "rows": rows,
    }
    if split != expected_split:
        raise ValueError("H2 split manifest differs from the immutable contract")
    csv_frame = pd.read_csv(split_csv, keep_default_na=False)
    if tuple(csv_frame.columns) != H2_SPLIT_CSV_COLUMNS:
        raise ValueError("H2 split CSV columns differ from the immutable contract")
    if csv_frame["sample_id"].astype(str).tolist() != [str(row["sample_id"]) for row in rows]:
        raise ValueError("H2 split CSV sample ordering mismatch")
    for field in ("stratum", "role", "digest_sha256"):
        if csv_frame[field].astype(str).tolist() != [str(row[field]) for row in rows]:
            raise ValueError(f"H2 split CSV {field} mismatch")
    expected_inner_digest = [
        "" if row["inner_digest_sha256"] is None else str(row["inner_digest_sha256"])
        for row in rows
    ]
    expected_inner_fold = [
        "" if row["inner_fold"] is None else str(int(row["inner_fold"]))
        for row in rows
    ]
    if csv_frame["inner_digest_sha256"].astype(str).tolist() != expected_inner_digest:
        raise ValueError("H2 split CSV inner digest mismatch")
    if csv_frame["inner_fold"].astype(str).tolist() != expected_inner_fold:
        raise ValueError("H2 split CSV inner fold mismatch")
    path_hash_fields = (
        ("context_path", "context_sha256"),
        ("context_metadata_path", "context_metadata_sha256"),
        ("base_prediction_path", "base_prediction_sha256"),
        ("checkpoint_path", "checkpoint_sha256"),
        ("fold_manifest_path", "fold_manifest_sha256"),
    )
    for path_field, hash_field in path_hash_fields:
        path_value = metadata.get(path_field)
        hash_value = metadata.get(hash_field)
        if not isinstance(path_value, str) or not isinstance(hash_value, str):
            raise ValueError(f"H2 prepare {path_field} binding is invalid")
        if not Path(path_value).exists() or sha256_path(path_value) != hash_value:
            raise ValueError(f"H2 prepare {path_field} path/hash mismatch")
    bound_inputs = metadata.get("bound_context_inputs")
    if (
        not isinstance(bound_inputs, dict)
        or set(bound_inputs) != H2_BOUND_CONTEXT_INPUTS
    ):
        raise ValueError("H2 prepare bound context inputs are invalid")
    for logical, evidence in bound_inputs.items():
        if (
            not isinstance(logical, str)
            or not isinstance(evidence, dict)
            or set(evidence) != {"path", "sha256"}
            or not isinstance(evidence.get("path"), str)
            or not isinstance(evidence.get("sha256"), str)
        ):
            raise ValueError("H2 prepare bound context input evidence is invalid")
        if not Path(evidence["path"]).exists() or sha256_path(evidence["path"]) != evidence["sha256"]:
            raise ValueError(f"H2 prepare bound context input changed: {logical}")
    for field, physical, expected_sha in (
        ("split_manifest_path", split_path, sha256_path(split_path)),
        ("split_csv_path", split_csv, sha256_path(split_csv)),
    ):
        if not same_path(str(metadata.get(field, "")), declared / physical.name):
            raise ValueError(f"H2 prepare {field} path mismatch")
        if metadata.get(field.replace("_path", "_sha256")) != expected_sha:
            raise ValueError(f"H2 prepare {field} hash mismatch")
    preflight_h2_output_paths(
        declared,
        declared.parent / f".{declared.name}.validator.tmp",
        input_paths=[
            *(str(metadata[field]) for field, _ in path_hash_fields),
            *(str(evidence["path"]) for evidence in bound_inputs.values()),
        ],
    )
    manifest = metadata.get("code_manifest")
    if not isinstance(manifest, dict) or not isinstance(manifest.get("entries"), list):
        raise ValueError("H2 prepare code manifest is invalid")
    entries = manifest["entries"]
    logical = [entry.get("logical_path") for entry in entries if isinstance(entry, dict)]
    if (
        logical != sorted(logical)
        or len(logical) != len(set(logical))
        or set(logical) != H2_PREPARE_CODE_SOURCES
    ):
        raise ValueError("H2 prepare code manifest ordering is invalid")
    declared_code = declared / "provenance" / "code"
    physical_code = root / "provenance" / "code"
    physical_files: set[Path] = set()
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"logical_path", "path", "sha256"}:
            raise ValueError("H2 prepare code manifest entry is invalid")
        declared_path = Path(str(entry["path"])).resolve(strict=False)
        relative = declared_path.relative_to(declared_code)
        physical = physical_code / relative
        if not physical.is_file() or sha256_path(physical) != entry["sha256"]:
            raise ValueError("H2 prepare code snapshot path/hash mismatch")
        physical_files.add(physical.resolve())
    observed_files = {path.resolve() for path in physical_code.rglob("*") if path.is_file()}
    observed_directories = {
        path.resolve() for path in physical_code.rglob("*") if path.is_dir()
    }
    expected_directories = expected_snapshot_directories(
        list(physical_files), physical_code
    )
    if (
        observed_files != physical_files
        or observed_directories != expected_directories
    ):
        raise ValueError("H2 prepare provenance contains unmanifested content")
    if metadata.get("code_fingerprint") != canonical_sha256(manifest):
        raise ValueError("H2 prepare code fingerprint mismatch")
    return metadata


def _require_array(
    arrays: Mapping[str, np.ndarray], name: str, rows: int
) -> np.ndarray:
    if name not in arrays:
        raise ValueError(f"H2 context is missing {name}")
    value = np.asarray(arrays[name])
    if value.ndim < 1 or value.shape[0] != rows or not np.isfinite(value).all():
        raise ValueError(f"H2 context {name} is invalid")
    return value


def feature_matrix(
    arrays: Mapping[str, np.ndarray], variant: str
) -> tuple[np.ndarray, list[str]]:
    """Build exactly the preregistered per-node features for one variant."""

    if variant not in H2_VARIANTS:
        raise ValueError(f"unsupported H2 feature variant {variant!r}")
    posterior = np.asarray(arrays.get("nuclei_posterior"))
    if posterior.ndim != 2 or posterior.shape[1] != 3:
        raise ValueError("H2 nuclei posterior must have shape [N, 3]")
    rows = posterior.shape[0]
    source_index = _require_array(arrays, "source_label_index", rows).astype(
        np.int64
    )
    if source_index.shape != (rows,) or np.any((source_index < 0) | (source_index > 2)):
        raise ValueError("H2 source label index is invalid")
    source_one_hot = np.eye(3, dtype=np.float32)[source_index]
    embedding = _require_array(arrays, "appearance_embedding", rows)
    if embedding.shape != (rows, 128):
        raise ValueError("H2 appearance embedding must have shape [N, 128]")
    scalar_names = (
        "nuclei_entropy",
        "nuclei_margin",
        "nuclei_max_probability",
        "nuclei_source_label_probability",
    )
    scalars = [
        _require_array(arrays, name, rows).reshape(rows, 1).astype(np.float32)
        for name in scalar_names
    ]
    parts = [posterior.astype(np.float32), *scalars, source_one_hot, embedding.astype(np.float32)]
    names = [
        *(f"nuclei_posterior_{index}" for index in range(3)),
        *scalar_names,
        *(f"source_label_one_hot_{index}" for index in range(3)),
        *(f"appearance_{index}" for index in range(128)),
    ]
    tissue = None
    if variant in {"N_H", "N_U", "N_U_M"}:
        tissue = _require_array(arrays, "tissue_posterior", rows).astype(np.float32)
        if tissue.shape != (rows, 6):
            raise ValueError("H2 tissue posterior must have shape [N, 6]")
    if variant == "N_H":
        hard = np.eye(6, dtype=np.float32)[tissue.argmax(axis=1)]
        parts.append(hard)
        names.extend(f"tissue_argmax_one_hot_{index}" for index in range(6))
    if variant in {"N_U", "N_U_M"}:
        parts.append(tissue)
        names.extend(f"tissue_posterior_{index}" for index in range(6))
        for name in ("tissue_entropy", "tissue_confidence"):
            parts.append(
                _require_array(arrays, name, rows)
                .reshape(rows, 1)
                .astype(np.float32)
            )
            names.append(name)
    if variant in {"N_M", "N_U_M"}:
        morphology = _require_array(arrays, "morphology", rows).astype(np.float32)
        if morphology.shape != (rows, 5):
            raise ValueError("H2 morphology must have shape [N, 5]")
        parts.append(morphology)
        names.extend(
            (
                "morphology_area",
                "morphology_perimeter",
                "morphology_circularity",
                "morphology_bbox_aspect_ratio",
                "morphology_eccentricity",
            )
        )
    matrix = np.concatenate(parts, axis=1).astype(np.float32, copy=False)
    if matrix.shape != (rows, len(names)) or not np.isfinite(matrix).all():
        raise ValueError("H2 feature matrix is invalid")
    return matrix, names


def apply_two_head_residual(
    *,
    source_label_index: np.ndarray,
    base_posterior: np.ndarray,
    nuclei_entropy: np.ndarray,
    tissue_entropy: np.ndarray,
    model_class_probability: np.ndarray,
    keep_probability: np.ndarray,
    residual_lambda: float,
    nuclei_entropy_min: float,
    tissue_entropy_max: float,
    proposal_margin_min: float,
    keep_threshold: float,
) -> dict[str, object]:
    """Apply the fixed abstaining residual without changing polygon scores."""

    source = np.asarray(source_label_index, dtype=np.int64)
    base = np.asarray(base_posterior, dtype=np.float64)
    model = np.asarray(model_class_probability, dtype=np.float64)
    keep = np.asarray(keep_probability, dtype=np.float64)
    n = len(source)
    if base.shape != (n, 3) or model.shape != (n, 3) or keep.shape != (n,):
        raise ValueError("H2 residual arrays have inconsistent shapes")
    for value, label in (
        (residual_lambda, "lambda"),
        (nuclei_entropy_min, "nuclei entropy threshold"),
        (tissue_entropy_max, "tissue entropy threshold"),
        (proposal_margin_min, "proposal margin threshold"),
        (keep_threshold, "keep threshold"),
    ):
        if not np.isfinite(value) or value < 0.0 or value > 1.0:
            raise ValueError(f"H2 {label} must be in [0, 1]")
    if not np.isfinite(base).all() or not np.isfinite(model).all() or not np.isfinite(keep).all():
        raise ValueError("H2 residual probabilities are non-finite")
    base = base / np.clip(base.sum(axis=1, keepdims=True), 1e-12, None)
    model = model / np.clip(model.sum(axis=1, keepdims=True), 1e-12, None)
    proposal = (1.0 - residual_lambda) * base + residual_lambda * model
    proposal /= np.clip(proposal.sum(axis=1, keepdims=True), 1e-12, None)
    order = np.sort(proposal, axis=1)
    margin = order[:, -1] - order[:, -2]
    proposed_label = proposal.argmax(axis=1)
    keep_mask = keep >= keep_threshold
    gate = (
        keep_mask
        & (np.asarray(nuclei_entropy).reshape(-1) >= nuclei_entropy_min)
        & (np.asarray(tissue_entropy).reshape(-1) <= tissue_entropy_max)
        & (margin >= proposal_margin_min)
        & (proposed_label != source)
    )
    labels = source.copy()
    labels[gate] = proposed_label[gate]
    return {
        "keep_mask": keep_mask,
        "label_index": labels.astype(np.uint8),
        "residual_posterior": proposal.astype(np.float32),
        "proposal_margin": margin.astype(np.float32),
        "relabel_count": int(gate.sum()),
        "drop_count": int((~keep_mask).sum()),
    }


def fit_two_head_logistic(
    features: np.ndarray,
    *,
    feature_names: Sequence[str],
    keep_target: np.ndarray,
    class_target: np.ndarray,
    seed: int = 2026,
) -> dict[str, object]:
    """Fit the fixed balanced two-head logistic model and serialize numeric state."""

    import warnings

    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    x = np.asarray(features, dtype=np.float64)
    keep = np.asarray(keep_target, dtype=np.int64)
    target = np.asarray(class_target, dtype=np.int64)
    if x.ndim != 2 or x.shape[0] != len(keep) or target.shape != keep.shape:
        raise ValueError("H2 logistic training arrays have inconsistent shapes")
    if x.shape[1] != len(feature_names) or len(set(feature_names)) != len(feature_names):
        raise ValueError("H2 logistic feature names are invalid")
    if not np.isfinite(x).all() or set(np.unique(keep)) != {0, 1}:
        raise ValueError("H2 logistic keep targets are invalid")
    matched = keep.astype(bool)
    if set(np.unique(target[matched])) != {0, 1, 2} or np.any(target[~matched] != -1):
        raise ValueError("H2 logistic class targets are invalid")
    scaler = StandardScaler().fit(x)
    scaled = scaler.transform(x)
    options = {
        "C": 1.0,
        "class_weight": "balanced",
        "solver": "lbfgs",
        "tol": 0.0001,
        "max_iter": 5000,
        "random_state": int(seed),
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        keep_model = LogisticRegression(**options).fit(scaled, keep)
        class_model = LogisticRegression(**options).fit(scaled[matched], target[matched])
    if any(issubclass(item.category, ConvergenceWarning) for item in caught):
        raise ValueError("H2 logistic model failed the fixed convergence contract")
    if keep_model.classes_.tolist() != [0, 1] or class_model.classes_.tolist() != [0, 1, 2]:
        raise ValueError("H2 logistic fitted class order mismatch")
    return {
        "schema_version": "puma_h2_two_head_logistic_v1",
        "seed": int(seed),
        "feature_names": list(feature_names),
        "scaler_mean": scaler.mean_.astype(np.float64).tolist(),
        "scaler_scale": scaler.scale_.astype(np.float64).tolist(),
        "keep_classes": keep_model.classes_.astype(int).tolist(),
        "keep_coefficient": keep_model.coef_.astype(np.float64).tolist(),
        "keep_intercept": keep_model.intercept_.astype(np.float64).tolist(),
        "class_classes": class_model.classes_.astype(int).tolist(),
        "class_coefficient": class_model.coef_.astype(np.float64).tolist(),
        "class_intercept": class_model.intercept_.astype(np.float64).tolist(),
        "training_nodes": int(len(x)),
        "matched_training_nodes": int(matched.sum()),
        "optimizer_iterations": {
            "keep": int(keep_model.n_iter_[0]),
            "class": int(class_model.n_iter_[0]),
            "converged": True,
        },
        "fixed_hyperparameters": options,
    }


def _stable_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.clip(exp.sum(axis=1, keepdims=True), 1e-12, None)


def predict_two_head_logistic(
    model: Mapping[str, object],
    features: np.ndarray,
    *,
    feature_names: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Run a serialized two-head model without loading a pickle artifact."""

    if model.get("schema_version") != "puma_h2_two_head_logistic_v1":
        raise ValueError("H2 logistic model schema mismatch")
    expected_hyperparameters = {
        "C": 1.0,
        "class_weight": "balanced",
        "solver": "lbfgs",
        "tol": 0.0001,
        "max_iter": 5000,
        "random_state": 2026,
    }
    if (
        model.get("seed") != 2026
        or model.get("keep_classes") != [0, 1]
        or model.get("class_classes") != [0, 1, 2]
        or not isinstance(model.get("optimizer_iterations"), dict)
        or model["optimizer_iterations"].get("converged") is not True
        or not 0 < int(model["optimizer_iterations"].get("keep", 0)) <= 5000
        or not 0 < int(model["optimizer_iterations"].get("class", 0)) <= 5000
        or model.get("fixed_hyperparameters") != expected_hyperparameters
    ):
        raise ValueError("H2 logistic fixed model contract mismatch")
    if model.get("feature_names") != list(feature_names):
        raise ValueError("H2 logistic feature order mismatch")
    x = np.asarray(features, dtype=np.float64)
    mean = np.asarray(model.get("scaler_mean"), dtype=np.float64)
    scale = np.asarray(model.get("scaler_scale"), dtype=np.float64)
    if x.ndim != 2 or mean.shape != (x.shape[1],) or scale.shape != mean.shape:
        raise ValueError("H2 logistic scaler shape mismatch")
    if not np.isfinite(x).all() or not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("H2 logistic scaler values are invalid")
    scaled = (x - mean) / scale
    keep_coef = np.asarray(model.get("keep_coefficient"), dtype=np.float64)
    keep_intercept = np.asarray(model.get("keep_intercept"), dtype=np.float64)
    class_coef = np.asarray(model.get("class_coefficient"), dtype=np.float64)
    class_intercept = np.asarray(model.get("class_intercept"), dtype=np.float64)
    if keep_coef.shape != (1, x.shape[1]) or keep_intercept.shape != (1,):
        raise ValueError("H2 keep-head parameter shape mismatch")
    if class_coef.shape != (3, x.shape[1]) or class_intercept.shape != (3,):
        raise ValueError("H2 class-head parameter shape mismatch")
    if not all(
        np.isfinite(value).all()
        for value in (keep_coef, keep_intercept, class_coef, class_intercept)
    ):
        raise ValueError("H2 logistic model parameters are non-finite")
    keep_logit = scaled @ keep_coef[0] + keep_intercept[0]
    keep_probability = 1.0 / (1.0 + np.exp(-np.clip(keep_logit, -60.0, 60.0)))
    class_probability = _stable_softmax(scaled @ class_coef.T + class_intercept)
    return keep_probability.astype(np.float32), class_probability.astype(np.float32)


def select_gate_candidate(
    rows: Sequence[Mapping[str, object]], *, base_mean_roi_micro_f1: float
) -> dict[str, object]:
    """Select only feasible inner-OOF rows with a deterministic tie break."""

    expected_fields = {
        *H2_GATE_PARAMETER_ORDER,
        "macro_f1",
        "other_f1",
        "mean_roi_micro_f1",
    }
    if not rows or any(set(row) != expected_fields for row in rows):
        raise ValueError("H2 gate candidate schema differs from the frozen grid")
    numeric_fields = (*H2_GATE_PARAMETER_ORDER, "macro_f1", "other_f1", "mean_roi_micro_f1")
    feasible: list[dict[str, object]] = []
    for row in rows:
        current = dict(row)
        try:
            numeric = {field: float(current[field]) for field in numeric_fields}
        except (TypeError, ValueError) as exc:
            raise ValueError("H2 gate candidate contains a non-numeric value") from exc
        if not all(np.isfinite(value) for value in numeric.values()):
            raise ValueError("H2 gate candidate contains a non-finite value")
        if numeric["mean_roi_micro_f1"] + 1e-12 >= float(base_mean_roi_micro_f1):
            feasible.append(current)
    if not feasible:
        raise ValueError("no H2 gate candidate preserves mean ROI micro F1")
    feasible.sort(
        key=lambda row: (
            -float(row["macro_f1"]),
            -float(row["other_f1"]),
            -float(row["mean_roi_micro_f1"]),
            tuple(float(row[field]) for field in H2_GATE_PARAMETER_ORDER),
        )
    )
    return feasible[0]
