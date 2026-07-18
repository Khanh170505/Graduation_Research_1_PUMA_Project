from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from puma_research.provenance import sha256_path
from puma_research.tissue_posterior import validate_tissue_posterior_artifact


def _write_artifact(tmp_path: Path) -> tuple[Path, Path, Path]:
    checkpoint = tmp_path / "best_checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    mask_dir = tmp_path / "masks"
    mask_dir.mkdir()
    mask_metadata = {
        "task": "tissue",
        "track": 1,
        "checkpoint_path": str(checkpoint.resolve()),
        "checkpoint_sha256": sha256_path(checkpoint),
        "checkpoint_run_id": "run-fold0",
        "config_sha256": "a" * 64,
        "fold": 0,
        "split_id": "puma_seed2026_fold0",
        "training_folds": [1, 2, 3, 4],
        "producer_record_id": "run-fold0:training",
        "predicted_sample_ids": ["sample-a"],
    }
    mask_metadata_path = mask_dir / "prediction_metadata.json"
    mask_metadata_path.write_text(json.dumps(mask_metadata), encoding="utf-8")

    posterior_dir = tmp_path / "posteriors"
    posterior_dir.mkdir()
    posterior = np.full((2, 3, 6), 1.0 / 6.0, dtype=np.float16)
    posterior_path = posterior_dir / "sample-a_tissue_posterior.npz"
    np.savez_compressed(posterior_path, posterior=posterior)
    metadata = {
        "schema_version": "puma_tissue_posterior_artifact_v1",
        "content_type": "tissue_posterior_npz_directory",
        "task": "tissue",
        "track": 1,
        "class_order": [
            "background",
            "tissue_stroma",
            "tissue_blood_vessel",
            "tissue_tumor",
            "tissue_epidermis",
            "tissue_necrosis",
        ],
        "dtype": "float16",
        "layout": "HWC",
        "checkpoint_path": str(checkpoint.resolve()),
        "checkpoint_sha256": sha256_path(checkpoint),
        "checkpoint_run_id": "run-fold0",
        "config_sha256": "a" * 64,
        "fold": 0,
        "split_id": "puma_seed2026_fold0",
        "training_folds": [1, 2, 3, 4],
        "producer_record_id": "run-fold0:training",
        "predicted_sample_ids": ["sample-a"],
        "mask_prediction_metadata_path": str(mask_metadata_path.resolve()),
        "mask_prediction_metadata_sha256": sha256_path(mask_metadata_path),
        "files": {
            "sample-a": {
                "path": str(posterior_path.resolve()),
                "sha256": sha256_path(posterior_path),
                "shape": [2, 3, 6],
                "dtype": "float16",
            }
        },
    }
    (posterior_dir / "posterior_metadata.json").write_text(
        json.dumps(metadata), encoding="utf-8"
    )
    return posterior_dir, checkpoint, mask_metadata_path


def test_separate_posterior_artifact_is_bound_and_validated(tmp_path: Path) -> None:
    posterior_dir, checkpoint, mask_metadata_path = _write_artifact(tmp_path)

    metadata = validate_tissue_posterior_artifact(
        posterior_dir,
        expected_sample_ids=["sample-a"],
        checkpoint_path=checkpoint,
        checkpoint_sha256=sha256_path(checkpoint),
        config_sha256="a" * 64,
        fold=0,
        mask_prediction_metadata_path=mask_metadata_path,
    )

    assert metadata["schema_version"] == "puma_tissue_posterior_artifact_v1"


def test_posterior_artifact_rejects_extra_content_and_broken_probabilities(
    tmp_path: Path,
) -> None:
    posterior_dir, checkpoint, mask_metadata_path = _write_artifact(tmp_path)
    (posterior_dir / "unexpected.txt").write_text("leak", encoding="utf-8")
    with pytest.raises(ValueError, match="extra or missing"):
        validate_tissue_posterior_artifact(
            posterior_dir,
            expected_sample_ids=["sample-a"],
            checkpoint_path=checkpoint,
            checkpoint_sha256=sha256_path(checkpoint),
            config_sha256="a" * 64,
            fold=0,
            mask_prediction_metadata_path=mask_metadata_path,
        )

    (posterior_dir / "unexpected.txt").unlink()
    posterior_path = posterior_dir / "sample-a_tissue_posterior.npz"
    np.savez_compressed(
        posterior_path,
        posterior=np.ones((2, 3, 6), dtype=np.float16),
    )
    metadata_path = posterior_dir / "posterior_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["files"]["sample-a"]["sha256"] = sha256_path(posterior_path)
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="normalized"):
        validate_tissue_posterior_artifact(
            posterior_dir,
            expected_sample_ids=["sample-a"],
            checkpoint_path=checkpoint,
            checkpoint_sha256=sha256_path(checkpoint),
            config_sha256="a" * 64,
            fold=0,
            mask_prediction_metadata_path=mask_metadata_path,
        )
