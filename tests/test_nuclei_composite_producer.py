from __future__ import annotations

from pathlib import Path

import pytest
import torch
import pandas as pd

from scripts.train_nuclei_composite import build_training_instances
from scripts.predict_nuclei_composite import (
    prediction_code_content_sha256,
    prediction_provenance_root,
    snapshot_prediction_sources,
)

from puma_research.nuclei_producer import (
    NUCLEI_COMPOSITE_CHECKPOINT_SCHEMA,
    validate_nuclei_composite_checkpoint,
)
from puma_research.provenance import atomic_write_json, canonical_sha256, sha256_path
from puma_research.provenance_v2 import _prediction_metadata_for_task
from puma_research.protocol_registry import (
    PROTOCOL_VERSION,
    get_evaluator_spec,
    split_id_for_fold,
)


def _checkpoint(*, fold: int = 0, track: int = 1) -> dict[str, object]:
    effective = {
        "schema_version": "puma_nuclei_composite_effective_config_v1",
        "protocol_version": PROTOCOL_VERSION,
        "task": "nuclei",
        "cli": {"fold": fold, "track": track},
        "track": track,
        "heldout_fold": fold,
        "split_id": split_id_for_fold(fold),
        "base_prediction_id": "nuclei-fold0",
        "classes": ["nuclei_tumor", "nuclei_lymphocyte", "nuclei_other"],
        "resolved_model": {
            "model_name": "tiny_heatmap_unet_plus_crop_classifier",
            "encoder_name": "internal_cnn",
            "encoder_weights": "none",
        },
        "selection_policy": "fixed_epochs_no_outer_fold",
        "outer_fold_labels_used_during_training": False,
        "training_folds": [1, 2, 3, 4],
        "oof_eligible": True,
        "inference_policy": {
            "threshold": 0.35,
            "min_distance": 6,
            "polygon_radius": 6.0,
            "min_class_score": 0.0,
            "class_thresholds": "",
        },
    }
    return {
        "producer_schema_version": NUCLEI_COMPOSITE_CHECKPOINT_SCHEMA,
        "training_record_id": "nuclei-fold0:training",
        "run_id": "nuclei-fold0",
        "protocol_version": PROTOCOL_VERSION,
        "task": "nuclei",
        "heldout_fold": fold,
        "split_id": split_id_for_fold(fold),
        "track": track,
        "classes": effective["classes"],
        "effective_config": effective,
        "config_sha256": canonical_sha256(effective),
        "detector_model": {"weight": torch.zeros(1)},
        "classifier_model": {"weight": torch.zeros(1)},
        "detector_image_size": 256,
        "crop_size": 64,
        "selection_policy": "fixed_epochs_no_outer_fold",
        "outer_fold_labels_used_during_training": False,
        "training_folds": [1, 2, 3, 4],
        "oof_eligible": True,
        "inference_policy": {
            "threshold": 0.35,
            "min_distance": 6,
            "polygon_radius": 6.0,
            "min_class_score": 0.0,
            "class_thresholds": "",
        },
    }


def test_composite_checkpoint_binds_both_models_fold_and_track() -> None:
    checkpoint = _checkpoint()

    assert validate_nuclei_composite_checkpoint(
        checkpoint, requested_fold=0, requested_track=1
    ) == canonical_sha256(checkpoint["effective_config"])


@pytest.mark.parametrize(
    "mutation,match",
    [
        ("missing_detector", "detector_model"),
        ("missing_classifier", "classifier_model"),
        ("bad_hash", "config_sha256"),
        ("wrong_fold", "fold"),
        ("wrong_track", "track"),
        ("outer_selection", "selection_policy"),
    ],
)
def test_composite_checkpoint_fails_closed(mutation: str, match: str) -> None:
    checkpoint = _checkpoint()
    requested_fold = 0
    requested_track = 1
    if mutation == "missing_detector":
        del checkpoint["detector_model"]
    elif mutation == "missing_classifier":
        del checkpoint["classifier_model"]
    elif mutation == "bad_hash":
        checkpoint["config_sha256"] = "0" * 64
    elif mutation == "wrong_fold":
        requested_fold = 1
    elif mutation == "wrong_track":
        requested_track = 2
    elif mutation == "outer_selection":
        checkpoint["selection_policy"] = "outer_fold_best"

    with pytest.raises(ValueError, match=match):
        validate_nuclei_composite_checkpoint(
            checkpoint,
            requested_fold=requested_fold,
            requested_track=requested_track,
        )


def test_training_instance_builder_never_reads_outer_fold_labels(tmp_path) -> None:
    image = tmp_path / "image.tif"
    from PIL import Image
    import numpy as np

    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(image)
    train_geojson = tmp_path / "train.json"
    train_geojson.write_text(
        '{"type":"FeatureCollection","features":[]}', encoding="utf-8"
    )
    missing_outer_geojson = tmp_path / "must-not-be-read.json"
    manifest = pd.DataFrame(
        [
            {
                "sample_id": "train",
                "image": str(image),
                "nuclei_geojson": str(train_geojson),
                "fold": 1,
            },
            {
                "sample_id": "outer",
                "image": str(image),
                "nuclei_geojson": str(missing_outer_geojson),
                "fold": 0,
            },
        ]
    )

    train_rois, instances = build_training_instances(manifest, heldout_fold=0, track=1)

    assert train_rois["sample_id"].tolist() == ["train"]
    assert instances.empty
    assert not missing_outer_geojson.exists()


def test_diagnostic_composite_checkpoint_is_usable_only_outside_oof() -> None:
    checkpoint = _checkpoint()
    checkpoint["oof_eligible"] = False
    checkpoint["effective_config"]["oof_eligible"] = False
    checkpoint["config_sha256"] = canonical_sha256(checkpoint["effective_config"])

    with pytest.raises(ValueError, match="not OOF eligible"):
        validate_nuclei_composite_checkpoint(
            checkpoint, requested_fold=0, requested_track=1
        )
    validate_nuclei_composite_checkpoint(
        checkpoint,
        requested_fold=0,
        requested_track=1,
        require_oof_eligible=False,
    )


def test_prediction_sources_are_snapshotted_and_hash_bound(tmp_path) -> None:
    manifest, fingerprint = snapshot_prediction_sources(tmp_path)

    assert manifest["schema_version"] == "puma_path_manifest_v1"
    assert len(fingerprint) == 64
    entries = {entry["logical_path"]: entry for entry in manifest["entries"]}
    assert {
        "predict_nuclei_composite",
        "predict_nuclei_detector",
        "train_nuclei",
        "train_nuclei_detector",
        "training",
        "nuclei_producer",
        "provenance_v2",
    } <= set(entries)
    for entry in entries.values():
        snapshot = Path(entry["path"])
        assert snapshot.is_file()
        assert tmp_path.resolve() in snapshot.parents
        assert sha256_path(snapshot) == entry["sha256"]


def test_prediction_source_snapshot_is_outside_closed_world_oof_directory(
    tmp_path,
) -> None:
    output = tmp_path / "fold_0"
    output.mkdir()
    provenance_root = prediction_provenance_root(output)
    manifest, fingerprint = snapshot_prediction_sources(
        provenance_root / "code" / "objects"
    )
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    atomic_write_json(
        output / "sample-a_nuclei.json",
        {"type": "Multiple polygons", "polygons": []},
    )
    metadata = {
        "task": "nuclei",
        "track": 1,
        "class_order": list(get_evaluator_spec("nuclei", track=1).class_order),
        "prediction_schema_version": "puma_nuclei_prediction_v1",
        "content_type": "nuclei_multiple_polygons_directory",
        "producer_schema_version": NUCLEI_COMPOSITE_CHECKPOINT_SCHEMA,
        "checkpoint_path": str(checkpoint.resolve()),
        "checkpoint_sha256": sha256_path(checkpoint),
        "config_sha256": "a" * 64,
        "fold": 0,
        "predicted_sample_ids": ["sample-a"],
        "prediction_code_manifest": manifest,
        "prediction_code_fingerprint": fingerprint,
        "prediction_code_content_sha256": prediction_code_content_sha256(manifest),
        "prediction_provenance_root": str(provenance_root.resolve()),
    }
    atomic_write_json(output / "prediction_metadata.json", metadata)

    loaded, schema, content_type = _prediction_metadata_for_task(
        task="nuclei",
        track=1,
        predictions=output,
        expected_sample_ids=["sample-a"],
        checkpoint_path=checkpoint,
        checkpoint_sha256=sha256_path(checkpoint),
        effective_config_sha256="a" * 64,
        fold=0,
    )

    assert loaded["prediction_code_fingerprint"] == fingerprint
    assert schema == "puma_nuclei_prediction_v1"
    assert content_type == "nuclei_multiple_polygons_directory"
    assert not any(path.is_dir() for path in output.iterdir())

    Path(manifest["entries"][0]["path"]).unlink()
    with pytest.raises(ValueError, match="prediction code manifest path/hash"):
        _prediction_metadata_for_task(
            task="nuclei",
            track=1,
            predictions=output,
            expected_sample_ids=["sample-a"],
            checkpoint_path=checkpoint,
            checkpoint_sha256=sha256_path(checkpoint),
            effective_config_sha256="a" * 64,
            fold=0,
        )
