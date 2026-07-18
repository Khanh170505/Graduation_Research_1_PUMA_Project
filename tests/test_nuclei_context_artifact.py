from __future__ import annotations

import numpy as np
import pytest

from puma_research.geojson_io import PolygonObject
from puma_research.nuclei_context import (
    normalized_entropy_rows,
    polygon_morphology,
    preflight_context_output_paths,
    validate_context_arrays,
    validate_context_source_rows,
    validate_square_polygon,
)
from scripts.export_nuclei_context_oof import snapshot_exporter_sources


def test_polygon_morphology_for_square_is_finite_and_geometric() -> None:
    values = polygon_morphology(
        [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]
    )

    np.testing.assert_allclose(values[:2], [4.0, 8.0], rtol=0, atol=1e-6)
    assert 0.78 < values[2] < 0.79
    np.testing.assert_allclose(values[3:], [1.0, 0.0], rtol=0, atol=1e-6)


def test_normalized_entropy_rows_handles_certain_and_uniform_rows() -> None:
    entropy = normalized_entropy_rows(
        np.asarray([[1.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float32)
    )

    np.testing.assert_allclose(entropy, [0.0, 1.0], rtol=0, atol=1e-6)


def test_square_polygon_contract_preserves_mean_vertex_centroid() -> None:
    centroid = validate_square_polygon(
        [(4.0, 14.0), (16.0, 14.0), (16.0, 26.0), (4.0, 26.0)],
        radius=6.0,
    )

    np.testing.assert_allclose(centroid, [10.0, 20.0], rtol=0, atol=1e-6)


def test_context_arrays_require_exact_shapes_probabilities_and_node_order() -> None:
    arrays = {
        "polygon_index": np.asarray([0, 1], dtype=np.int32),
        "centroid_xy": np.zeros((2, 2), dtype=np.float32),
        "source_label_index": np.asarray([0, 2], dtype=np.uint8),
        "source_polygon_score": np.asarray([0.8, 0.7], dtype=np.float32),
        "nuclei_posterior": np.asarray(
            [[0.8, 0.1, 0.1], [0.1, 0.2, 0.7]], dtype=np.float32
        ),
        "nuclei_entropy": normalized_entropy_rows(
            np.asarray([[0.8, 0.1, 0.1], [0.1, 0.2, 0.7]], dtype=np.float32)
        ),
        "nuclei_margin": np.asarray([0.7, 0.5], dtype=np.float32),
        "nuclei_max_probability": np.asarray([0.8, 0.7], dtype=np.float32),
        "nuclei_source_label_probability": np.asarray([0.8, 0.7], dtype=np.float32),
        "appearance_embedding": np.zeros((2, 128), dtype=np.float16),
        "morphology": np.zeros((2, 5), dtype=np.float32),
        "tissue_posterior": np.full((2, 6), 1.0 / 6.0, dtype=np.float32),
        "tissue_entropy": np.ones(2, dtype=np.float32),
        "tissue_confidence": np.full(2, 1.0 / 6.0, dtype=np.float32),
    }

    validate_context_arrays(arrays, rows=2, nuclei_classes=3, tissue_classes=6)

    arrays["polygon_index"] = np.asarray([1, 0], dtype=np.int32)
    try:
        validate_context_arrays(arrays, rows=2, nuclei_classes=3, tissue_classes=6)
    except ValueError as exc:
        assert "polygon_index" in str(exc)
    else:
        raise AssertionError("out-of-order node IDs must be rejected")


def test_preflight_rejects_outputs_inside_predictions_or_gt_root(tmp_path) -> None:
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    gt_root = tmp_path / "data" / "labels"
    gt_root.mkdir(parents=True)
    gt = gt_root / "sample.geojson"
    gt.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="input directory"):
        preflight_context_output_paths(
            predictions / "context",
            tmp_path / "temp",
            input_directories=[predictions],
            forbidden_source_paths=[gt],
        )
    with pytest.raises(ValueError, match="forbidden GT"):
        preflight_context_output_paths(
            gt_root / "context",
            tmp_path / "temp",
            input_directories=[predictions],
            forbidden_source_paths=[gt],
        )


def test_context_rows_are_bound_to_source_polygon_and_tissue_sample() -> None:
    object_ = PolygonObject(
        label="nuclei_tumor",
        score=0.4,
        points=[(-5.0, -5.0), (7.0, -5.0), (7.0, 7.0), (-5.0, 7.0)],
    )
    tissue_map = np.full((3, 3, 6), 1.0 / 6.0, dtype=np.float32)
    nuclei = np.asarray([[0.8, 0.1, 0.1]], dtype=np.float32)
    tissue = np.full((1, 6), 1.0 / 6.0, dtype=np.float32)
    arrays = {
        "polygon_index": np.asarray([0], dtype=np.int32),
        "centroid_xy": np.asarray([[1.0, 1.0]], dtype=np.float32),
        "source_label_index": np.asarray([0], dtype=np.uint8),
        "source_polygon_score": np.asarray([0.4], dtype=np.float32),
        "nuclei_posterior": nuclei,
        "nuclei_entropy": normalized_entropy_rows(nuclei),
        "nuclei_margin": np.asarray([0.7], dtype=np.float32),
        "nuclei_max_probability": np.asarray([0.8], dtype=np.float32),
        "nuclei_source_label_probability": np.asarray([0.8], dtype=np.float32),
        "appearance_embedding": np.zeros((1, 128), dtype=np.float16),
        "morphology": polygon_morphology(object_.points)[None, :],
        "tissue_posterior": tissue,
        "tissue_entropy": normalized_entropy_rows(tissue),
        "tissue_confidence": np.asarray([1.0 / 6.0], dtype=np.float32),
    }

    validate_context_source_rows(
        arrays,
        [object_],
        classes=["nuclei_tumor", "nuclei_lymphocyte", "nuclei_other"],
        polygon_radius=6.0,
        tissue_map=tissue_map,
    )

    arrays["centroid_xy"][0, 0] = 2.0
    with pytest.raises(ValueError, match="centroid"):
        validate_context_source_rows(
            arrays,
            [object_],
            classes=["nuclei_tumor", "nuclei_lymphocyte", "nuclei_other"],
            polygon_radius=6.0,
            tissue_map=tissue_map,
        )


def test_exporter_snapshot_contains_leakage_guard_and_label_code(tmp_path) -> None:
    manifest, _ = snapshot_exporter_sources(tmp_path / "snapshot")

    logical_paths = {
        str(entry["logical_path"])
        for entry in manifest["entries"]
    }
    assert {"audit_oof_manifest", "labels"}.issubset(logical_paths)
