from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from puma_research.protocol_registry import get_evaluator_spec, split_id_for_fold


ROOT = Path(__file__).resolve().parents[1]


def _run(script: str, arguments: list[str]) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = "src"
    return subprocess.run(
        [sys.executable, script, *arguments],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("scope", ["official_preliminary", "official_final"])
@pytest.mark.parametrize(
    ("script", "extra"),
    [
        ("scripts/evaluate_tissue_protocol_fold.py", []),
        ("scripts/evaluate_nuclei_official_fold.py", ["--track", "1"]),
    ],
)
def test_local_evaluators_reject_official_scopes_before_inputs_or_output(
    tmp_path: Path, scope: str, script: str, extra: list[str]
) -> None:
    output = tmp_path / "never-created" / "report.json"
    completed = _run(
        script,
        [
            "--manifest",
            str(tmp_path / "absent-manifest.csv"),
            "--pred-dir",
            str(tmp_path / "absent-predictions"),
            "--fold",
            "0",
            *extra,
            "--score-scope",
            scope,
            "--base-prediction-id",
            "local-only",
            "--output-json",
            str(output),
        ],
    )

    assert completed.returncode != 0
    assert "local evaluator rejects official challenge score_scope" in (
        completed.stdout + completed.stderr
    )
    assert not output.exists()
    assert not output.parent.exists()


@pytest.fixture
def tissue_fixture(tmp_path: Path) -> tuple[Path, Path]:
    pred_dir = tmp_path / "tissue-predictions"
    pred_dir.mkdir()
    rows: list[str] = ["sample_id,tissue_mask,fold"]
    for sample_id in ("sample_b", "sample_a"):
        gt = tmp_path / f"{sample_id}-gt.tif"
        Image.fromarray(np.array([[1, 2], [3, 0]], dtype=np.uint8)).save(gt)
        Image.fromarray(np.array([[1, 2], [3, 0]], dtype=np.uint8)).save(
            pred_dir / f"{sample_id}_tissue_mask.tif"
        )
        rows.append(f"{sample_id},{gt},0")
    manifest = tmp_path / "tissue-manifest.csv"
    manifest.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return manifest, pred_dir


@pytest.mark.parametrize("scope", ["fair_cv", "diagnostic_pretrained"])
def test_tissue_evaluator_accepts_local_scopes_with_registry_report(
    tmp_path: Path, tissue_fixture: tuple[Path, Path], scope: str
) -> None:
    manifest, pred_dir = tissue_fixture
    output = tmp_path / f"tissue-{scope}.json"
    completed = _run(
        "scripts/evaluate_tissue_protocol_fold.py",
        [
            "--manifest",
            str(manifest),
            "--pred-dir",
            str(pred_dir),
            "--fold",
            "0",
            "--score-scope",
            scope,
            "--base-prediction-id",
            "tiny-tissue",
            "--output-json",
            str(output),
        ],
    )

    assert completed.returncode == 0, completed.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    spec = get_evaluator_spec("tissue")
    assert report["protocol_version"] == "puma_protocol_v1"
    assert report["score_scope"] == scope
    assert report["split_id"] == split_id_for_fold(0)
    assert report["aggregation_method"] == spec.aggregation_method.value
    assert report["evaluator_revision"] == spec.evaluator_revision
    assert report["metric_schema_version"] == spec.metric_schema_version
    assert report["label_schema_version"] == spec.label_schema_version
    assert report["upstream_repository_url"] == spec.repository_url
    assert report["upstream_commit"] == spec.upstream_commit
    assert report["evaluator_source_sha256"] == spec.source_sha256
    assert report["class_order"] == list(spec.class_order)
    assert report["sample_ids"] == ["sample_a", "sample_b"]
    assert report["samples"] == 2


@pytest.fixture
def nuclei_fixture(tmp_path: Path) -> tuple[Path, Path]:
    gt = tmp_path / "sample.geojson"
    gt.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {
                            "classification": {"name": "nuclei_tumor"}
                        },
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [
                                [[-1, -1], [1, -1], [1, 1], [-1, 1]]
                            ],
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    tissue_mask = tmp_path / "sample-tissue.tif"
    Image.fromarray(np.array([[3, 3], [3, 3]], dtype=np.uint8)).save(tissue_mask)
    manifest = tmp_path / "nuclei-manifest.csv"
    manifest.write_text(
        f"sample_id,nuclei_geojson,tissue_mask,fold\nsample,{gt},{tissue_mask},0\n",
        encoding="utf-8",
    )
    pred_dir = tmp_path / "nuclei-predictions"
    pred_dir.mkdir()
    (pred_dir / "sample_nuclei.json").write_text(
        json.dumps(
            {
                "type": "Multiple polygons",
                "polygons": [
                    {
                        "name": "nuclei_tumor",
                        "score": 1.0,
                        "path_points": [
                            [-1, -1, 0],
                            [1, -1, 0],
                            [1, 1, 0],
                            [-1, 1, 0],
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return manifest, pred_dir


@pytest.mark.parametrize("scope", ["fair_cv", "diagnostic_pretrained"])
def test_nuclei_evaluator_accepts_local_scopes_with_registry_report(
    tmp_path: Path, nuclei_fixture: tuple[Path, Path], scope: str
) -> None:
    manifest, pred_dir = nuclei_fixture
    output = tmp_path / f"nuclei-{scope}.json"
    completed = _run(
        "scripts/evaluate_nuclei_official_fold.py",
        [
            "--manifest",
            str(manifest),
            "--pred-dir",
            str(pred_dir),
            "--fold",
            "0",
            "--track",
            "1",
            "--score-scope",
            scope,
            "--base-prediction-id",
            "tiny-nuclei",
            "--output-json",
            str(output),
        ],
    )

    assert completed.returncode == 0, completed.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    spec = get_evaluator_spec("nuclei", track=1)
    assert report["protocol_version"] == "puma_protocol_v1"
    assert report["score_scope"] == scope
    assert report["split_id"] == split_id_for_fold(0)
    assert report["aggregation_method"] == spec.aggregation_method.value
    assert report["evaluator_revision"] == spec.evaluator_revision
    assert report["metric_schema_version"] == spec.metric_schema_version
    assert report["label_schema_version"] == spec.label_schema_version
    assert report["class_order"] == list(spec.class_order)
    assert report["distance_threshold"] == 15.0
    assert report["upstream_commit"] == spec.upstream_commit
    assert report["evaluator_source_sha256"] == spec.source_sha256
    assert report["diagnostic_error_by_tissue_schema_version"] == (
        "puma_diagnostic_error_by_tissue_v1"
    )
    diagnostic = report["diagnostic_error_by_tissue"]
    assert diagnostic["evaluation_only"] is True
    assert diagnostic["model_input_allowed"] is False
    assert diagnostic["per_sample"][0]["reconstruction"]["passed"] is True
    assert report["sample_ids"] == ["sample"]
    assert report["samples"] == 1


@pytest.mark.parametrize("threshold", ["14.0", "nan", "inf", "-inf"])
def test_nuclei_evaluator_rejects_nonregistry_radius_before_inputs_or_output(
    tmp_path: Path, threshold: str
) -> None:
    output = tmp_path / "never-created" / f"radius-{threshold}.json"
    completed = _run(
        "scripts/evaluate_nuclei_official_fold.py",
        [
            "--manifest",
            str(tmp_path / "absent-manifest.csv"),
            "--pred-dir",
            str(tmp_path / "absent-predictions"),
            "--fold",
            "0",
            "--track",
            "1",
            f"--distance-threshold={threshold}",
            "--score-scope",
            "fair_cv",
            "--base-prediction-id",
            "local-only",
            "--output-json",
            str(output),
        ],
    )

    assert completed.returncode != 0
    assert "distance threshold must be exactly finite numeric 15.0" in (
        completed.stdout + completed.stderr
    )
    assert not output.exists()
    assert not output.parent.exists()
