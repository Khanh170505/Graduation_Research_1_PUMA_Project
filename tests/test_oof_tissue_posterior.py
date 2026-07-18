from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from PIL import Image

from puma_research.oof_tissue_posterior import (
    audit_tissue_posterior_oof_records,
    build_tissue_posterior_oof_record,
)
from puma_research.provenance import sha256_path
from puma_research.protocol_registry import get_evaluator_spec
from puma_research.tissue_posterior import (
    TISSUE_POSTERIOR_CONTENT_TYPE,
    TISSUE_POSTERIOR_SCHEMA,
)
from test_foundation_oof_root_trust import _full_five_fold_records
from scripts.build_tissue_posterior_oof_manifest import (
    build_posterior_manifest_from_spec,
)


def _posterior_fixture(tmp_path: Path):
    mask_records, sample_folds, mask_root = _full_five_fold_records(tmp_path)
    posterior_root = tmp_path / "five-fold-posteriors"
    posterior_root.mkdir()
    image_paths: dict[str, str] = {}
    posterior_records = []
    for fold in range(5):
        sample_id = f"sample-{fold}"
        mask_record = next(record for record in mask_records if record.heldout_fold == fold)
        image_path = tmp_path / f"{sample_id}.tif"
        Image.fromarray(np.zeros((2, 2, 3), dtype=np.uint8)).save(image_path)
        image_paths[sample_id] = str(image_path)
        fold_dir = posterior_root / f"fold-{fold}"
        fold_dir.mkdir()
        posterior_path = fold_dir / f"{sample_id}_tissue_posterior.npz"
        posterior = np.full((2, 2, 6), 1.0 / 6.0, dtype=np.float16)
        np.savez_compressed(posterior_path, posterior=posterior)
        mask_metadata_path = Path(mask_record.prediction_metadata_path)
        mask_metadata = json.loads(mask_metadata_path.read_text(encoding="utf-8"))
        metadata = {
            "schema_version": TISSUE_POSTERIOR_SCHEMA,
            "content_type": TISSUE_POSTERIOR_CONTENT_TYPE,
            "task": "tissue",
            "track": 1,
            "class_order": list(get_evaluator_spec("tissue").class_order),
            "dtype": "float16",
            "layout": "HWC",
            "checkpoint_path": mask_record.checkpoint_path,
            "checkpoint_sha256": mask_record.checkpoint_sha256,
            "checkpoint_run_id": mask_metadata["checkpoint_run_id"],
            "config_sha256": mask_metadata["config_sha256"],
            "fold": fold,
            "split_id": mask_record.split_id,
            "training_folds": mask_record.training_folds,
            "producer_record_id": mask_record.producer_record_id,
            "predicted_sample_ids": [sample_id],
            "mask_prediction_metadata_path": str(mask_metadata_path.resolve()),
            "mask_prediction_metadata_sha256": sha256_path(mask_metadata_path),
            "files": {
                sample_id: {
                    "path": str(posterior_path.resolve()),
                    "sha256": sha256_path(posterior_path),
                    "shape": [2, 2, 6],
                    "dtype": "float16",
                }
            },
        }
        (fold_dir / "posterior_metadata.json").write_text(
            json.dumps(metadata), encoding="utf-8"
        )
        posterior_records.append(
            build_tissue_posterior_oof_record(
                [mask_record], posterior_path=fold_dir
            )
        )
    return (
        mask_records,
        posterior_records,
        sample_folds,
        image_paths,
        mask_root,
        posterior_root,
    )


def test_full_posterior_oof_is_anchored_to_certified_mask_oof(tmp_path: Path) -> None:
    masks, posteriors, folds, images, mask_root, posterior_root = _posterior_fixture(
        tmp_path
    )

    report = audit_tissue_posterior_oof_records(
        posteriors,
        mask_oof_records=masks,
        authoritative_sample_folds=folds,
        authoritative_image_paths=images,
        allowed_mask_roots=[mask_root],
        allowed_posterior_roots=[posterior_root],
        forbidden_source_paths=[],
    )

    assert report.passed and report.certified
    assert report.unique_samples == 5
    assert report.covered_folds == [0, 1, 2, 3, 4]

    mask_manifest = tmp_path / "mask-oof.json"
    mask_manifest.write_text(
        json.dumps([asdict(record) for record in masks]), encoding="utf-8"
    )
    materialized = build_posterior_manifest_from_spec(
        {
            "mask_oof_manifest": str(mask_manifest),
            "posteriors": [
                {
                    "fold": fold,
                    "posterior_path": str(posterior_root / f"fold-{fold}"),
                }
                for fold in range(5)
            ],
        }
    )
    assert [record["heldout_fold"] for record in materialized] == list(range(5))


def test_posterior_oof_rejects_partial_coverage_and_post_build_mutation(
    tmp_path: Path,
) -> None:
    masks, posteriors, folds, images, mask_root, posterior_root = _posterior_fixture(
        tmp_path
    )
    partial = audit_tissue_posterior_oof_records(
        posteriors[:-1],
        mask_oof_records=masks,
        authoritative_sample_folds=folds,
        authoritative_image_paths=images,
        allowed_mask_roots=[mask_root],
        allowed_posterior_roots=[posterior_root],
        forbidden_source_paths=[],
    )
    assert not partial.certified
    assert any("coverage" in error or "missing" in error for error in partial.errors)

    (posterior_root / "fold-0" / "unexpected.txt").write_text(
        "mutation", encoding="utf-8"
    )
    mutated = audit_tissue_posterior_oof_records(
        posteriors,
        mask_oof_records=masks,
        authoritative_sample_folds=folds,
        authoritative_image_paths=images,
        allowed_mask_roots=[mask_root],
        allowed_posterior_roots=[posterior_root],
        forbidden_source_paths=[],
    )
    assert not mutated.certified
    assert any("hash" in error or "extra" in error for error in mutated.errors)
