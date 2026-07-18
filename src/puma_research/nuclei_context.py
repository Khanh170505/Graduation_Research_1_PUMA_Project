"""Strict feature primitives for OOF tissue-to-nuclei co-reasoning."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .path_identity import is_path_within, same_path
from .provenance import canonical_sha256, sha256_path
from .protocol_registry import PROTOCOL_VERSION, get_evaluator_spec, split_id_for_fold
from .geojson_io import PolygonObject, read_multiple_polygons
from .instance_export import sample_tissue_posterior_at_xy


NUCLEI_CONTEXT_SCHEMA = "puma_nuclei_tissue_context_v1"
NUCLEI_CONTEXT_CONTENT_TYPE = "nuclei_instance_context_npz_directory"
MORPHOLOGY_FEATURES = (
    "area",
    "perimeter",
    "circularity",
    "bbox_aspect_ratio",
    "eccentricity",
)
CONTEXT_ARRAY_KEYS = (
    "polygon_index",
    "centroid_xy",
    "source_label_index",
    "source_polygon_score",
    "nuclei_posterior",
    "nuclei_entropy",
    "nuclei_margin",
    "nuclei_max_probability",
    "nuclei_source_label_probability",
    "appearance_embedding",
    "morphology",
    "tissue_posterior",
    "tissue_entropy",
    "tissue_confidence",
)


def normalized_entropy_rows(probabilities: np.ndarray) -> np.ndarray:
    """Return entropy in [0, 1] for each probability row."""

    values = np.asarray(probabilities, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 2:
        raise ValueError("probabilities must have shape NxC with C >= 2")
    if not np.isfinite(values).all() or np.any(values < 0.0):
        raise ValueError("probabilities must be finite and non-negative")
    mass = values.sum(axis=1, keepdims=True)
    if np.any(mass <= 0.0):
        raise ValueError("probability rows must have positive mass")
    normalized = values / mass
    terms = np.zeros_like(normalized)
    positive = normalized > 0.0
    terms[positive] = normalized[positive] * np.log(normalized[positive])
    return (-(terms.sum(axis=1)) / math.log(values.shape[1])).astype(np.float32)


def polygon_morphology(points: Sequence[Sequence[float]]) -> np.ndarray:
    """Compute geometry-only morphology without reading any label source."""

    xy = np.asarray(points, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[0] < 3 or xy.shape[1] < 2:
        raise ValueError("polygon requires at least three 2D points")
    xy = xy[:, :2]
    if not np.isfinite(xy).all():
        raise ValueError("polygon coordinates must be finite")
    shifted = np.roll(xy, -1, axis=0)
    area = 0.5 * abs(float(np.sum(xy[:, 0] * shifted[:, 1] - shifted[:, 0] * xy[:, 1])))
    perimeter = float(np.linalg.norm(shifted - xy, axis=1).sum())
    circularity = 0.0 if perimeter <= 0.0 else 4.0 * math.pi * area / (perimeter**2)
    width = float(xy[:, 0].max() - xy[:, 0].min())
    height = float(xy[:, 1].max() - xy[:, 1].min())
    longest = max(width, height)
    aspect = 0.0 if longest <= 0.0 else min(width, height) / longest
    centered = xy - xy.mean(axis=0, keepdims=True)
    covariance = centered.T @ centered / max(len(centered), 1)
    eigenvalues = np.linalg.eigvalsh(covariance)
    major = max(float(eigenvalues[-1]), 0.0)
    minor = max(float(eigenvalues[0]), 0.0)
    eccentricity = 0.0 if major <= 0.0 else math.sqrt(max(0.0, 1.0 - minor / major))
    return np.asarray(
        [area, perimeter, circularity, aspect, eccentricity], dtype=np.float32
    )


def validate_square_polygon(
    points: Sequence[Sequence[float]], *, radius: float
) -> np.ndarray:
    """Validate the exact axis-aligned `square_polygon_v1` producer contract."""

    xy = np.asarray(points, dtype=np.float64)
    if xy.shape != (4, 2) or not np.isfinite(xy).all():
        raise ValueError("source polygon must contain four finite 2D vertices")
    if not math.isfinite(float(radius)) or radius <= 0.0:
        raise ValueError("polygon radius must be positive and finite")
    centroid = xy.mean(axis=0)
    expected = np.asarray(
        [
            [centroid[0] - radius, centroid[1] - radius],
            [centroid[0] + radius, centroid[1] - radius],
            [centroid[0] + radius, centroid[1] + radius],
            [centroid[0] - radius, centroid[1] + radius],
        ],
        dtype=np.float64,
    )
    if not np.allclose(xy, expected, rtol=0.0, atol=1e-5):
        raise ValueError("source polygon differs from square_polygon_v1")
    return centroid.astype(np.float32)


def _require_array(
    arrays: Mapping[str, np.ndarray],
    name: str,
    *,
    dtype: np.dtype,
    shape: tuple[int, ...],
) -> np.ndarray:
    value = arrays.get(name)
    if not isinstance(value, np.ndarray):
        raise ValueError(f"context array {name} is missing")
    if value.dtype != dtype or value.shape != shape:
        raise ValueError(
            f"context array {name} dtype/shape mismatch: "
            f"expected {dtype} {shape}, found {value.dtype} {value.shape}"
        )
    if not np.isfinite(value).all():
        raise ValueError(f"context array {name} contains non-finite values")
    return value


def validate_context_arrays(
    arrays: Mapping[str, np.ndarray],
    *,
    rows: int,
    nuclei_classes: int,
    tissue_classes: int,
    embedding_dim: int = 128,
) -> None:
    """Validate one per-ROI context archive before a refiner can consume it."""

    expected_names = set(CONTEXT_ARRAY_KEYS)
    if set(arrays) != expected_names:
        raise ValueError("context archive keys mismatch")
    if isinstance(rows, bool) or not isinstance(rows, int) or rows < 0:
        raise ValueError("context row count is invalid")
    polygon_index = _require_array(
        arrays, "polygon_index", dtype=np.dtype("int32"), shape=(rows,)
    )
    if not np.array_equal(polygon_index, np.arange(rows, dtype=np.int32)):
        raise ValueError("context polygon_index must be contiguous and ordered")
    _require_array(
        arrays, "centroid_xy", dtype=np.dtype("float32"), shape=(rows, 2)
    )
    class_index = _require_array(
        arrays, "source_label_index", dtype=np.dtype("uint8"), shape=(rows,)
    )
    if rows and (int(class_index.min()) < 0 or int(class_index.max()) >= nuclei_classes):
        raise ValueError("context source_label_index is outside class order")
    source_score = _require_array(
        arrays, "source_polygon_score", dtype=np.dtype("float32"), shape=(rows,)
    )
    if np.any(source_score < 0.0) or np.any(source_score > 1.0):
        raise ValueError("context source polygon score is outside probability bounds")
    nuclei = _require_array(
        arrays,
        "nuclei_posterior",
        dtype=np.dtype("float32"),
        shape=(rows, nuclei_classes),
    )
    tissue = _require_array(
        arrays,
        "tissue_posterior",
        dtype=np.dtype("float32"),
        shape=(rows, tissue_classes),
    )
    for name, probabilities in (("nuclei", nuclei), ("tissue", tissue)):
        if np.any(probabilities < 0.0) or np.any(probabilities > 1.0):
            raise ValueError(f"context {name} posterior is outside probability bounds")
        if not np.allclose(probabilities.sum(axis=1), 1.0, atol=2e-4, rtol=0.0):
            raise ValueError(f"context {name} posterior is not normalized")
    nuclei_entropy = _require_array(
        arrays, "nuclei_entropy", dtype=np.dtype("float32"), shape=(rows,)
    )
    nuclei_margin = _require_array(
        arrays, "nuclei_margin", dtype=np.dtype("float32"), shape=(rows,)
    )
    nuclei_max = _require_array(
        arrays,
        "nuclei_max_probability",
        dtype=np.dtype("float32"),
        shape=(rows,),
    )
    source_probability = _require_array(
        arrays,
        "nuclei_source_label_probability",
        dtype=np.dtype("float32"),
        shape=(rows,),
    )
    for name, values in (
        ("nuclei_entropy", nuclei_entropy),
        ("nuclei_margin", nuclei_margin),
        ("nuclei_max_probability", nuclei_max),
        ("nuclei_source_label_probability", source_probability),
    ):
        if np.any(values < 0.0) or np.any(values > 1.0):
            raise ValueError(f"context {name} is outside bounds")
    if not np.allclose(
        nuclei_entropy, normalized_entropy_rows(nuclei), atol=2e-4, rtol=0.0
    ):
        raise ValueError("context nuclei entropy mismatch")
    sorted_probs = np.sort(nuclei, axis=1)
    expected_margin = sorted_probs[:, -1] - sorted_probs[:, -2]
    if not np.allclose(nuclei_margin, expected_margin, atol=2e-4, rtol=0.0):
        raise ValueError("context nuclei margin mismatch")
    if not np.allclose(nuclei_max, nuclei.max(axis=1), atol=2e-4, rtol=0.0):
        raise ValueError("context nuclei max probability mismatch")
    if rows and not np.allclose(
        source_probability,
        nuclei[np.arange(rows), class_index.astype(np.int64)],
        atol=2e-4,
        rtol=0.0,
    ):
        raise ValueError("context nuclei source label probability mismatch")
    _require_array(
        arrays,
        "appearance_embedding",
        dtype=np.dtype("float16"),
        shape=(rows, embedding_dim),
    )
    morphology = _require_array(
        arrays,
        "morphology",
        dtype=np.dtype("float32"),
        shape=(rows, len(MORPHOLOGY_FEATURES)),
    )
    if np.any(morphology < 0.0):
        raise ValueError("context morphology contains negative values")
    tissue_entropy = _require_array(
        arrays, "tissue_entropy", dtype=np.dtype("float32"), shape=(rows,)
    )
    tissue_confidence = _require_array(
        arrays, "tissue_confidence", dtype=np.dtype("float32"), shape=(rows,)
    )
    if not np.allclose(tissue_entropy, normalized_entropy_rows(tissue), atol=2e-4, rtol=0.0):
        raise ValueError("context tissue entropy mismatch")
    if not np.allclose(tissue_confidence, tissue.max(axis=1), atol=2e-4, rtol=0.0):
        raise ValueError("context tissue confidence mismatch")


def _load_json_object(path: Path, label: str) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is invalid JSON") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _validate_source_manifest(
    manifest: object,
    fingerprint: object,
    *,
    declared_provenance_root: Path,
    physical_provenance_root: Path,
) -> None:
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != "puma_path_manifest_v1"
        or set(manifest) != {"schema_version", "entries"}
    ):
        raise ValueError("context exporter code manifest schema mismatch")
    entries = manifest.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError("context exporter code manifest is empty")
    logical_paths: list[str] = []
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {
            "logical_path",
            "path",
            "sha256",
        }:
            raise ValueError("context exporter code manifest entry mismatch")
        logical = entry["logical_path"]
        path = entry["path"]
        sha = entry["sha256"]
        if not isinstance(logical, str) or not logical:
            raise ValueError("context exporter code logical path is invalid")
        if not isinstance(path, str) or not is_path_within(
            path, declared_provenance_root
        ):
            raise ValueError("context exporter source is outside provenance root")
        try:
            relative = Path(path).resolve(strict=False).relative_to(
                declared_provenance_root.resolve(strict=False)
            )
        except ValueError as exc:
            raise ValueError("context exporter source path is not relative") from exc
        physical = physical_provenance_root / relative
        if not physical.is_file() or sha256_path(physical) != sha:
            raise ValueError("context exporter source path/hash mismatch")
        logical_paths.append(logical)
    if logical_paths != sorted(logical_paths) or len(logical_paths) != len(
        set(logical_paths)
    ):
        raise ValueError("context exporter code manifest order/uniqueness mismatch")
    if not isinstance(fingerprint, str) or canonical_sha256(manifest) != fingerprint:
        raise ValueError("context exporter code fingerprint mismatch")


def preflight_context_output_paths(
    output: str | Path,
    temporary: str | Path,
    *,
    input_directories: Sequence[str | Path],
    forbidden_source_paths: Sequence[str | Path],
) -> None:
    """Reject any context output that could mutate an input or GT source root."""

    output_path = Path(output).resolve(strict=False)
    temporary_path = Path(temporary).resolve(strict=False)
    if same_path(output_path, temporary_path):
        raise ValueError("context output and temporary path must be distinct")
    for candidate in (output_path, temporary_path):
        for source in input_directories:
            if is_path_within(candidate, source) or is_path_within(source, candidate):
                raise ValueError("context output overlaps an input directory")
        for source in forbidden_source_paths:
            source_path = Path(source).resolve(strict=False)
            if is_path_within(source_path, candidate) or is_path_within(
                candidate, source_path.parent
            ):
                raise ValueError("context output overlaps a forbidden GT source root")


def validate_context_source_rows(
    arrays: Mapping[str, np.ndarray],
    objects: Sequence[PolygonObject],
    *,
    classes: Sequence[str],
    polygon_radius: float,
    tissue_map: np.ndarray,
) -> None:
    """Bind numeric rows back to immutable source polygons and tissue posterior."""

    if len(objects) != len(arrays["polygon_index"]):
        raise ValueError("context/source polygon row count mismatch")
    for index, obj in enumerate(objects):
        if obj.label not in classes:
            raise ValueError("context source polygon class is invalid")
        centroid = validate_square_polygon(obj.points, radius=polygon_radius)
        if not np.allclose(
            arrays["centroid_xy"][index], centroid, atol=1e-5, rtol=0.0
        ):
            raise ValueError("context centroid differs from source polygon")
        if int(arrays["source_label_index"][index]) != classes.index(obj.label):
            raise ValueError("context source label differs from source polygon")
        if not np.isclose(
            float(arrays["source_polygon_score"][index]),
            float(obj.score),
            atol=2e-6,
            rtol=2e-6,
        ):
            raise ValueError("context source score differs from source polygon")
        expected_morphology = polygon_morphology(obj.points)
        if not np.allclose(
            arrays["morphology"][index],
            expected_morphology,
            atol=2e-5,
            rtol=2e-5,
        ):
            raise ValueError("context morphology differs from source polygon")
        cx, cy = (float(value) for value in centroid)
        px, py = int(round(cx)), int(round(cy))
        if px < 0 or py < 0 or py >= tissue_map.shape[0] or px >= tissue_map.shape[1]:
            raise ValueError("context source centroid is outside tissue posterior")
        expected_tissue = sample_tissue_posterior_at_xy(tissue_map, cx, cy)
        if not np.allclose(
            arrays["tissue_posterior"][index],
            expected_tissue,
            atol=2e-4,
            rtol=0.0,
        ):
            raise ValueError("context tissue posterior sampling mismatch")
    if np.any(
        arrays["source_polygon_score"]
        > arrays["nuclei_source_label_probability"] + 2e-4
    ):
        raise ValueError("source polygon score exceeds source-label probability")


def validate_nuclei_context_artifact(
    context_dir: str | Path,
    *,
    declared_context_dir: str | Path | None = None,
    expected_sample_ids: Sequence[str],
    fold: int,
    track: int,
    checkpoint_path: str | Path,
    checkpoint_sha256: str,
    prediction_path: str | Path,
    prediction_sha256: str,
    tissue_posterior_path: str | Path,
    tissue_posterior_sha256: str,
    tissue_oof_manifest_path: str | Path,
    tissue_oof_manifest_sha256: str,
    fold_manifest_path: str | Path,
    fold_manifest_sha256: str,
    tissue_ground_truth_manifest_path: str | Path,
    tissue_ground_truth_manifest_sha256: str,
    producer_ledger_path: str | Path,
    producer_ledger_sha256: str,
    producer_record_id: str,
    producer_row_sha256: str,
    prediction_metadata_path: str | Path,
    prediction_metadata_sha256: str,
    mask_oof_manifest_path: str | Path,
    mask_oof_manifest_sha256: str,
    tissue_oof_audit_report_path: str | Path,
    tissue_oof_audit_report_sha256: str,
    tissue_posterior_metadata_path: str | Path,
    tissue_posterior_metadata_sha256: str,
    tissue_posterior_record: Mapping[str, object],
) -> dict[str, object]:
    """Re-hash and validate a closed-world per-instance H2 context artifact."""

    root = Path(context_dir)
    declared_root = (
        root.resolve(strict=False)
        if declared_context_dir is None
        else Path(declared_context_dir).resolve(strict=False)
    )
    metadata_path = root / "feature_metadata.json"
    if not root.is_dir() or not metadata_path.is_file():
        raise ValueError("nuclei context directory or metadata is missing")
    metadata = _load_json_object(metadata_path, "nuclei context metadata")
    sample_ids = sorted(str(value) for value in expected_sample_ids)
    nuclei_classes = list(get_evaluator_spec("nuclei", track=track).class_order)
    tissue_classes = list(get_evaluator_spec("tissue").class_order)
    expected = {
        "schema_version": NUCLEI_CONTEXT_SCHEMA,
        "content_type": NUCLEI_CONTEXT_CONTENT_TYPE,
        "task": "nuclei_context",
        "consumer_task": "nuclei_refiner",
        "protocol_version": PROTOCOL_VERSION,
        "fold": int(fold),
        "split_id": split_id_for_fold(int(fold)),
        "track": int(track),
        "training_folds": sorted(set(range(5)) - {int(fold)}),
        "sample_ids": sample_ids,
        "sample_ids_sha256": canonical_sha256(
            {
                "schema_version": "puma_bound_protocol_sample_ids_v1",
                "sample_ids": sample_ids,
            }
        ),
        "nuclei_class_order": nuclei_classes,
        "tissue_class_order": tissue_classes,
        "embedding_dim": 128,
        "morphology_features": list(MORPHOLOGY_FEATURES),
        "checkpoint_sha256": checkpoint_sha256,
        "prediction_sha256": prediction_sha256,
        "tissue_posterior_sha256": tissue_posterior_sha256,
        "tissue_oof_manifest_sha256": tissue_oof_manifest_sha256,
        "fold_manifest_sha256": fold_manifest_sha256,
        "tissue_ground_truth_manifest_sha256": tissue_ground_truth_manifest_sha256,
        "producer_ledger_sha256": producer_ledger_sha256,
        "producer_record_id": producer_record_id,
        "producer_row_sha256": producer_row_sha256,
        "prediction_metadata_sha256": prediction_metadata_sha256,
        "mask_oof_manifest_sha256": mask_oof_manifest_sha256,
        "tissue_oof_audit_report_sha256": tissue_oof_audit_report_sha256,
        "tissue_posterior_metadata_sha256": tissue_posterior_metadata_sha256,
        "coordinate_contract": "mean_of_four_square_vertices_then_python_round_v1",
        "crop_contract": "pil_rgb_square_black_padding_bilinear_div255_v1",
        "entropy_contract": "normalized_shannon_entropy_v1",
        "polygon_contract": "square_polygon_v1",
        "out_of_bounds_contract": "reject_v1",
        "source_polygon_score_contract": (
            "original_detector_probability_times_selected_class_probability_v1"
        ),
        "context_path": str(declared_root),
        "input_hashes_unchanged": True,
    }
    for field, value in expected.items():
        if metadata.get(field) != value:
            raise ValueError(f"nuclei context metadata {field} mismatch")
    path_bindings = {
        "checkpoint_path": checkpoint_path,
        "prediction_path": prediction_path,
        "tissue_posterior_path": tissue_posterior_path,
        "tissue_oof_manifest_path": tissue_oof_manifest_path,
        "fold_manifest_path": fold_manifest_path,
        "tissue_ground_truth_manifest_path": tissue_ground_truth_manifest_path,
        "producer_ledger_path": producer_ledger_path,
        "prediction_metadata_path": prediction_metadata_path,
        "mask_oof_manifest_path": mask_oof_manifest_path,
        "tissue_oof_audit_report_path": tissue_oof_audit_report_path,
        "tissue_posterior_metadata_path": tissue_posterior_metadata_path,
    }
    for field, value in path_bindings.items():
        if not same_path(str(metadata.get(field, "")), value):
            raise ValueError(f"nuclei context metadata {field} mismatch")
    hash_bindings = (
        (checkpoint_path, checkpoint_sha256, "checkpoint"),
        (prediction_path, prediction_sha256, "prediction"),
        (tissue_posterior_path, tissue_posterior_sha256, "tissue posterior"),
        (
            tissue_oof_manifest_path,
            tissue_oof_manifest_sha256,
            "tissue OOF manifest",
        ),
        (fold_manifest_path, fold_manifest_sha256, "fold manifest"),
        (
            tissue_ground_truth_manifest_path,
            tissue_ground_truth_manifest_sha256,
            "tissue ground-truth manifest",
        ),
        (producer_ledger_path, producer_ledger_sha256, "producer ledger"),
        (
            prediction_metadata_path,
            prediction_metadata_sha256,
            "prediction metadata",
        ),
        (mask_oof_manifest_path, mask_oof_manifest_sha256, "mask OOF manifest"),
        (
            tissue_oof_audit_report_path,
            tissue_oof_audit_report_sha256,
            "tissue OOF audit report",
        ),
        (
            tissue_posterior_metadata_path,
            tissue_posterior_metadata_sha256,
            "tissue posterior metadata",
        ),
    )
    for path, expected_sha, label in hash_bindings:
        if not Path(path).exists() or sha256_path(path) != expected_sha:
            raise ValueError(f"nuclei context bound {label} path/hash mismatch")
    if is_path_within(declared_root, prediction_path) or is_path_within(
        declared_root, tissue_posterior_path
    ):
        raise ValueError("nuclei context output overlaps an input directory")
    live_audit = metadata.get("live_tissue_oof_audit")
    if not isinstance(live_audit, dict) or live_audit.get("certified") is not True:
        raise ValueError("nuclei context tissue OOF re-audit is not certified")
    audit_report = _load_json_object(
        Path(tissue_oof_audit_report_path), "bound tissue OOF audit report"
    )
    if audit_report.get("certified") is not True:
        raise ValueError("bound tissue OOF audit report is not certified")
    if metadata.get("tissue_posterior_record") != dict(tissue_posterior_record):
        raise ValueError("nuclei context tissue posterior record mismatch")
    prediction_metadata = _load_json_object(
        Path(prediction_metadata_path), "bound nuclei prediction metadata"
    )
    if metadata.get("inference_policy_sha256") != prediction_metadata.get(
        "inference_policy_sha256"
    ):
        raise ValueError("nuclei context inference policy binding mismatch")
    for field in (
        "checkpoint_run_id",
        "config_sha256",
        "prediction_code_fingerprint",
        "prediction_code_content_sha256",
    ):
        if metadata.get(field) != prediction_metadata.get(field):
            raise ValueError(f"nuclei context prediction {field} binding mismatch")
    provenance_root_value = metadata.get("exporter_provenance_root")
    if not isinstance(provenance_root_value, str):
        raise ValueError("nuclei context exporter provenance root is invalid")
    declared_provenance_root = Path(provenance_root_value).resolve(strict=False)
    if not is_path_within(declared_provenance_root, declared_root):
        raise ValueError("nuclei context exporter provenance layout is invalid")
    try:
        relative_provenance = declared_provenance_root.relative_to(declared_root)
    except ValueError as exc:
        raise ValueError("nuclei context exporter provenance layout is invalid") from exc
    physical_provenance_root = root / relative_provenance
    if not physical_provenance_root.is_dir():
        raise ValueError("nuclei context exporter provenance root is missing")
    _validate_source_manifest(
        metadata.get("exporter_code_manifest"),
        metadata.get("exporter_code_fingerprint"),
        declared_provenance_root=declared_provenance_root,
        physical_provenance_root=physical_provenance_root,
    )
    code_manifest = metadata.get("exporter_code_manifest")
    assert isinstance(code_manifest, dict)
    logical_paths = {
        str(entry["logical_path"])
        for entry in code_manifest["entries"]  # type: ignore[index]
    }
    if not {"audit_oof_manifest", "labels"}.issubset(logical_paths):
        raise ValueError("nuclei context exporter provenance is incomplete")
    content_identity = {
        "schema_version": "puma_prediction_code_identity_v1",
        "entries": [
            {"logical_path": entry["logical_path"], "sha256": entry["sha256"]}
            for entry in code_manifest["entries"]  # type: ignore[index]
        ],
    }
    if metadata.get("exporter_code_content_sha256") != canonical_sha256(
        content_identity
    ):
        raise ValueError("nuclei context exporter code content hash mismatch")
    files = metadata.get("files")
    if not isinstance(files, dict) or set(files) != set(sample_ids):
        raise ValueError("nuclei context file manifest mismatch")
    expected_names = {
        f"{sample_id}_nuclei_context_features.npz" for sample_id in sample_ids
    } | {metadata_path.name}
    actual_names = {path.name for path in root.iterdir() if path.is_file()}
    directory_names = {path.name for path in root.iterdir() if path.is_dir()}
    if actual_names != expected_names or directory_names != {"provenance"}:
        raise ValueError("nuclei context directory contains extra or missing content")
    total_rows = 0
    for sample_id in sample_ids:
        path = root / f"{sample_id}_nuclei_context_features.npz"
        evidence = files.get(sample_id)
        if not isinstance(evidence, dict) or set(evidence) != {
            "path",
            "sha256",
            "rows",
            "arrays",
        }:
            raise ValueError("nuclei context file evidence schema mismatch")
        if (
            not same_path(
                str(evidence.get("path", "")),
                declared_root / f"{sample_id}_nuclei_context_features.npz",
            )
            or evidence.get("sha256") != sha256_path(path)
        ):
            raise ValueError("nuclei context file path/hash mismatch")
        rows = evidence.get("rows")
        if isinstance(rows, bool) or not isinstance(rows, int) or rows < 0:
            raise ValueError("nuclei context row evidence is invalid")
        with np.load(path, allow_pickle=False) as archive:
            arrays = {name: np.asarray(archive[name]) for name in archive.files}
        validate_context_arrays(
            arrays,
            rows=rows,
            nuclei_classes=len(nuclei_classes),
            tissue_classes=len(tissue_classes),
        )
        source_objects = read_multiple_polygons(
            Path(prediction_path) / f"{sample_id}_nuclei.json"
        )
        tissue_file = (
            Path(tissue_posterior_path)
            / f"{sample_id}_tissue_posterior.npz"
        )
        with np.load(tissue_file, allow_pickle=False) as archive:
            tissue_map = np.asarray(archive["posterior"], dtype=np.float32)
        validate_context_source_rows(
            arrays,
            source_objects,
            classes=nuclei_classes,
            polygon_radius=float(prediction_metadata["polygon_radius"]),
            tissue_map=tissue_map,
        )
        observed_arrays = {
            name: {"dtype": str(arrays[name].dtype), "shape": list(arrays[name].shape)}
            for name in sorted(arrays)
        }
        if evidence.get("arrays") != observed_arrays:
            raise ValueError("nuclei context array evidence mismatch")
        total_rows += rows
    if metadata.get("total_instances") != total_rows:
        raise ValueError("nuclei context total instance count mismatch")
    try:
        fold_frame = pd.read_csv(
            fold_manifest_path, usecols=["sample_id", "fold", "image"]
        )
    except Exception as exc:
        raise ValueError("nuclei context fold manifest cannot be read") from exc
    observed_ids = sorted(
        fold_frame.loc[fold_frame["fold"].astype(int) == int(fold), "sample_id"]
        .astype(str)
        .tolist()
    )
    if observed_ids != sample_ids:
        raise ValueError("nuclei context fold manifest sample coverage mismatch")
    return metadata


def validate_nuclei_context_artifact_from_metadata(
    context_dir: str | Path,
) -> dict[str, object]:
    """Validate a committed artifact using every identity declared in its metadata."""

    root = Path(context_dir)
    metadata = _load_json_object(
        root / "feature_metadata.json", "nuclei context metadata"
    )
    required = (
        "sample_ids",
        "fold",
        "track",
        "checkpoint_path",
        "checkpoint_sha256",
        "prediction_path",
        "prediction_sha256",
        "tissue_posterior_path",
        "tissue_posterior_sha256",
        "tissue_oof_manifest_path",
        "tissue_oof_manifest_sha256",
        "fold_manifest_path",
        "fold_manifest_sha256",
        "tissue_ground_truth_manifest_path",
        "tissue_ground_truth_manifest_sha256",
        "producer_ledger_path",
        "producer_ledger_sha256",
        "producer_record_id",
        "producer_row_sha256",
        "prediction_metadata_path",
        "prediction_metadata_sha256",
        "mask_oof_manifest_path",
        "mask_oof_manifest_sha256",
        "tissue_oof_audit_report_path",
        "tissue_oof_audit_report_sha256",
        "tissue_posterior_metadata_path",
        "tissue_posterior_metadata_sha256",
        "tissue_posterior_record",
    )
    missing = [field for field in required if field not in metadata]
    if missing:
        raise ValueError(f"nuclei context metadata is missing bindings: {missing}")
    return validate_nuclei_context_artifact(
        root,
        expected_sample_ids=metadata["sample_ids"],  # type: ignore[arg-type]
        fold=int(metadata["fold"]),
        track=int(metadata["track"]),
        checkpoint_path=str(metadata["checkpoint_path"]),
        checkpoint_sha256=str(metadata["checkpoint_sha256"]),
        prediction_path=str(metadata["prediction_path"]),
        prediction_sha256=str(metadata["prediction_sha256"]),
        tissue_posterior_path=str(metadata["tissue_posterior_path"]),
        tissue_posterior_sha256=str(metadata["tissue_posterior_sha256"]),
        tissue_oof_manifest_path=str(metadata["tissue_oof_manifest_path"]),
        tissue_oof_manifest_sha256=str(metadata["tissue_oof_manifest_sha256"]),
        fold_manifest_path=str(metadata["fold_manifest_path"]),
        fold_manifest_sha256=str(metadata["fold_manifest_sha256"]),
        tissue_ground_truth_manifest_path=str(
            metadata["tissue_ground_truth_manifest_path"]
        ),
        tissue_ground_truth_manifest_sha256=str(
            metadata["tissue_ground_truth_manifest_sha256"]
        ),
        producer_ledger_path=str(metadata["producer_ledger_path"]),
        producer_ledger_sha256=str(metadata["producer_ledger_sha256"]),
        producer_record_id=str(metadata["producer_record_id"]),
        producer_row_sha256=str(metadata["producer_row_sha256"]),
        prediction_metadata_path=str(metadata["prediction_metadata_path"]),
        prediction_metadata_sha256=str(metadata["prediction_metadata_sha256"]),
        mask_oof_manifest_path=str(metadata["mask_oof_manifest_path"]),
        mask_oof_manifest_sha256=str(metadata["mask_oof_manifest_sha256"]),
        tissue_oof_audit_report_path=str(
            metadata["tissue_oof_audit_report_path"]
        ),
        tissue_oof_audit_report_sha256=str(
            metadata["tissue_oof_audit_report_sha256"]
        ),
        tissue_posterior_metadata_path=str(
            metadata["tissue_posterior_metadata_path"]
        ),
        tissue_posterior_metadata_sha256=str(
            metadata["tissue_posterior_metadata_sha256"]
        ),
        tissue_posterior_record=metadata["tissue_posterior_record"],  # type: ignore[arg-type]
    )
