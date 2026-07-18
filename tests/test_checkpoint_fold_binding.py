from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from puma_research.provenance import canonical_sha256


ROOT = Path(__file__).resolve().parents[1]


def _effective(fold: object = 0) -> dict[str, object]:
    return {
        "cli": {"fold": fold},
        "resolved_model": {
            "model_name": "tiny_unet",
            "encoder_name": "tiny_unet_internal",
            "encoder_weights": "none",
        },
        "num_classes": 6,
    }


def _checkpoint() -> dict[str, object]:
    effective = _effective()
    return {
        "model": {},
        "model_name": "tiny_unet",
        "encoder_name": "tiny_unet_internal",
        "encoder_weights": "none",
        "num_classes": 6,
        "image_size": 16,
        "run_id": "fold-bound-run",
        "effective_config": effective,
        "config_sha256": canonical_sha256(effective),
        "protocol_version": "puma_protocol_v1",
        "heldout_fold": 0,
        "split_id": "puma_seed2026_fold0",
    }


@pytest.mark.parametrize(
    ("case", "requested_fold"),
    [
        ("requested_mismatch", 1),
        ("explicit_effective_conflict", 0),
        ("split_conflict", 0),
        ("malformed_fold", 0),
        ("tampered_hash", 0),
    ],
)
def test_predictor_fold_conflicts_fail_before_manifest_or_output(
    tmp_path: Path, case: str, requested_fold: int
) -> None:
    checkpoint = deepcopy(_checkpoint())
    if case == "explicit_effective_conflict":
        effective = _effective(1)
        checkpoint["effective_config"] = effective
        checkpoint["config_sha256"] = canonical_sha256(effective)
    elif case == "split_conflict":
        checkpoint["split_id"] = "puma_seed2026_fold1"
    elif case == "malformed_fold":
        checkpoint["heldout_fold"] = 0.0
    elif case == "tampered_hash":
        checkpoint["config_sha256"] = "0" * 64

    checkpoint_path = tmp_path / f"{case}.pt"
    torch.save(checkpoint, checkpoint_path)
    output = tmp_path / "never-created" / case
    env = os.environ.copy()
    env["PYTHONPATH"] = "src"
    completed = subprocess.run(
        [
            sys.executable,
            "scripts/predict_tissue.py",
            "--checkpoint",
            str(checkpoint_path),
            "--manifest",
            str(tmp_path / "absent-manifest.csv"),
            "--fold",
            str(requested_fold),
            "--output-dir",
            str(output),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    message = completed.stdout + completed.stderr
    assert completed.returncode != 0
    assert "absent-manifest" not in message
    assert "fold" in message or "config_sha256" in message
    assert not output.exists()
    assert not output.parent.exists()
