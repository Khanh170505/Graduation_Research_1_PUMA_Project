"""Strict, separately fingerprinted tissue-posterior artifacts for OOF consumers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np

from .path_identity import same_path
from .provenance import sha256_path
from .protocol_registry import get_evaluator_spec, split_id_for_fold


TISSUE_POSTERIOR_SCHEMA = "puma_tissue_posterior_artifact_v1"
TISSUE_POSTERIOR_CONTENT_TYPE = "tissue_posterior_npz_directory"


def _load_json_object(path: Path, label: str) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is invalid") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def validate_tissue_posterior_artifact(
    posterior_dir: str | Path,
    *,
    expected_sample_ids: Iterable[str],
    checkpoint_path: str | Path,
    checkpoint_sha256: str,
    config_sha256: str,
    fold: int,
    mask_prediction_metadata_path: str | Path,
) -> dict[str, object]:
    """Validate a posterior cache and its binding to a strict mask producer."""

    root = Path(posterior_dir)
    metadata_path = root / "posterior_metadata.json"
    if not root.is_dir() or not metadata_path.is_file():
        raise ValueError("tissue posterior artifact directory or metadata is missing")
    metadata = _load_json_object(metadata_path, "tissue posterior metadata")
    sample_ids = sorted(str(sample_id) for sample_id in expected_sample_ids)
    class_order = list(get_evaluator_spec("tissue").class_order)
    training_folds = sorted(set(range(5)) - {int(fold)})
    expected = {
        "schema_version": TISSUE_POSTERIOR_SCHEMA,
        "content_type": TISSUE_POSTERIOR_CONTENT_TYPE,
        "task": "tissue",
        "track": 1,
        "class_order": class_order,
        "dtype": "float16",
        "layout": "HWC",
        "checkpoint_sha256": checkpoint_sha256,
        "config_sha256": config_sha256,
        "fold": int(fold),
        "split_id": split_id_for_fold(int(fold)),
        "training_folds": training_folds,
        "predicted_sample_ids": sample_ids,
    }
    for field, value in expected.items():
        if metadata.get(field) != value:
            raise ValueError(f"tissue posterior metadata {field} mismatch")
    if not same_path(str(metadata.get("checkpoint_path", "")), checkpoint_path):
        raise ValueError("tissue posterior metadata checkpoint_path mismatch")
    checkpoint = Path(checkpoint_path)
    if not checkpoint.is_file() or sha256_path(checkpoint) != checkpoint_sha256:
        raise ValueError("tissue posterior checkpoint path/hash mismatch")

    mask_metadata_path = Path(mask_prediction_metadata_path)
    if (
        not same_path(
            str(metadata.get("mask_prediction_metadata_path", "")),
            mask_metadata_path,
        )
        or not mask_metadata_path.is_file()
        or metadata.get("mask_prediction_metadata_sha256")
        != sha256_path(mask_metadata_path)
    ):
        raise ValueError("tissue posterior mask metadata binding mismatch")
    mask_metadata = _load_json_object(
        mask_metadata_path, "bound tissue mask prediction metadata"
    )
    shared_fields = (
        "task",
        "track",
        "checkpoint_path",
        "checkpoint_sha256",
        "checkpoint_run_id",
        "config_sha256",
        "fold",
        "split_id",
        "training_folds",
        "producer_record_id",
        "predicted_sample_ids",
    )
    for field in shared_fields:
        posterior_value = metadata.get(field)
        mask_value = mask_metadata.get(field)
        if field == "checkpoint_path":
            if not same_path(str(posterior_value or ""), str(mask_value or "")):
                raise ValueError("tissue posterior/mask checkpoint_path mismatch")
        elif posterior_value != mask_value:
            raise ValueError(f"tissue posterior/mask {field} mismatch")

    files = metadata.get("files")
    if not isinstance(files, dict) or set(files) != set(sample_ids):
        raise ValueError("tissue posterior metadata file manifest mismatch")
    expected_names = {
        f"{sample_id}_tissue_posterior.npz" for sample_id in sample_ids
    } | {metadata_path.name}
    actual_names = {path.name for path in root.iterdir() if path.is_file()}
    if actual_names != expected_names or any(path.is_dir() for path in root.iterdir()):
        raise ValueError("tissue posterior directory contains extra or missing content")

    for sample_id in sample_ids:
        posterior_path = root / f"{sample_id}_tissue_posterior.npz"
        evidence = files.get(sample_id)
        if not isinstance(evidence, dict):
            raise ValueError("tissue posterior file evidence is invalid")
        if (
            not same_path(str(evidence.get("path", "")), posterior_path)
            or evidence.get("sha256") != sha256_path(posterior_path)
        ):
            raise ValueError("tissue posterior file path/hash mismatch")
        try:
            with np.load(posterior_path, allow_pickle=False) as archive:
                if set(archive.files) != {"posterior"}:
                    raise ValueError("tissue posterior NPZ keys mismatch")
                posterior = np.asarray(archive["posterior"])
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("tissue posterior NPZ is invalid") from exc
        if posterior.dtype != np.float16 or posterior.ndim != 3:
            raise ValueError("tissue posterior dtype/layout mismatch")
        if posterior.shape[-1] != len(class_order):
            raise ValueError("tissue posterior class dimension mismatch")
        if evidence.get("shape") != list(posterior.shape) or evidence.get(
            "dtype"
        ) != str(posterior.dtype):
            raise ValueError("tissue posterior file evidence shape/dtype mismatch")
        posterior32 = posterior.astype(np.float32)
        if not np.isfinite(posterior32).all():
            raise ValueError("tissue posterior contains non-finite values")
        if posterior32.min() < 0.0 or posterior32.max() > 1.0:
            raise ValueError("tissue posterior values are outside probability bounds")
        if not np.allclose(posterior32.sum(axis=-1), 1.0, atol=2e-3, rtol=0.0):
            raise ValueError("tissue posterior probabilities are not normalized")
    return metadata
