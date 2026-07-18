from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd

from puma_research.geojson_io import read_geojson, read_multiple_polygons
from puma_research.h2_nested import (
    H2_DEV_TARGET_SCHEMA,
    build_dev_target_arrays,
    preflight_h2_output_paths,
    validate_h2_dev_target_artifact,
    validate_h2_prepare_artifact,
)
from puma_research.nuclei_context import validate_nuclei_context_artifact_from_metadata
from puma_research.provenance import atomic_write_json, canonical_sha256, sha256_path
from puma_research.provenance_v2 import snapshot_path_manifest


def _declare_snapshot_paths(
    manifest: dict[str, object], *, physical_root: Path, declared_root: Path
) -> tuple[dict[str, object], str]:
    entries = manifest.get("entries")
    if not isinstance(entries, list):
        raise ValueError("H2 target source manifest entries are invalid")
    declared_entries = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("H2 target source manifest entry is invalid")
        physical = Path(str(entry["path"])).resolve(strict=False)
        relative = physical.relative_to(physical_root.resolve(strict=False))
        declared_entries.append(
            {
                "logical_path": entry["logical_path"],
                "path": str((declared_root / relative).resolve(strict=False)),
                "sha256": entry["sha256"],
            }
        )
    declared = {
        "schema_version": manifest["schema_version"],
        "entries": declared_entries,
    }
    return declared, canonical_sha256(declared)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Materialize two-head targets for H2 development ROIs only."
    )
    parser.add_argument("--prepare-dir", required=True)
    parser.add_argument("--context-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    started = time.perf_counter()
    prepare_path = Path(args.prepare_dir).resolve()
    context_path = Path(args.context_dir).resolve()
    output = Path(args.output_dir).resolve(strict=False)
    temporary = output.parent / f".{output.name}.{os.getpid()}.tmp"
    if output.exists() or temporary.exists():
        raise SystemExit("Refusing to overwrite H2 development target artifact")
    try:
        prepare = validate_h2_prepare_artifact(prepare_path)
        context = validate_nuclei_context_artifact_from_metadata(context_path)
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    if (
        not Path(str(prepare["context_path"])).samefile(context_path)
        or prepare["context_sha256"] != sha256_path(context_path)
    ):
        raise SystemExit("H2 prepare/context identity mismatch")
    split_path = Path(str(prepare["split_manifest_path"])).resolve()
    import json

    split = json.loads(split_path.read_text(encoding="utf-8"))
    dev_rows = [row for row in split["rows"] if row["role"] == "development"]
    dev_ids = [str(row["sample_id"]) for row in dev_rows]
    if len(dev_ids) != 28:
        raise SystemExit("H2 development target split must contain 28 samples")
    fold_manifest = Path(str(context["fold_manifest_path"])).resolve()
    frame = pd.read_csv(
        fold_manifest, usecols=["sample_id", "fold", "nuclei_geojson"]
    )
    frame["sample_id"] = frame["sample_id"].astype(str)
    dev_frame = frame[frame["sample_id"].isin(dev_ids)].copy()
    if sorted(dev_frame["sample_id"].tolist()) != sorted(dev_ids):
        raise SystemExit("H2 development target GT manifest coverage mismatch")
    gt_paths = {
        str(row.sample_id): Path(str(row.nuclei_geojson)).resolve()
        for row in dev_frame.itertuples(index=False)
    }
    bound_inputs = [
        prepare_path,
        context_path,
        Path(str(context["prediction_path"])),
        fold_manifest,
        *gt_paths.values(),
    ]
    context_bound = prepare.get("bound_context_inputs")
    if not isinstance(context_bound, dict):
        raise SystemExit("H2 prepare bound context input evidence is invalid")
    bound_inputs.extend(Path(str(value["path"])) for value in context_bound.values())
    preflight_h2_output_paths(
        output,
        temporary,
        input_paths=bound_inputs,
    )

    classes = list(context["nuclei_class_order"])
    if classes != ["nuclei_tumor", "nuclei_lymphocyte", "nuclei_other"]:
        raise SystemExit("H2 development targets require Track 1 class order")
    prediction_path = Path(str(context["prediction_path"])).resolve()
    temporary.mkdir(parents=True, exist_ok=False)
    physical_code = temporary / "provenance" / "code"
    declared_code = output / "provenance" / "code"
    repo = Path(__file__).resolve().parents[1]
    physical_manifest, _ = snapshot_path_manifest(
        {
            "build_h2_dev_targets": Path(__file__),
            "geojson_io": repo / "src/puma_research/geojson_io.py",
            "h2_nested": repo / "src/puma_research/h2_nested.py",
            "instance_export": repo / "src/puma_research/instance_export.py",
            "labels": repo / "src/puma_research/labels.py",
            "metrics": repo / "src/puma_research/metrics.py",
            "nuclei_context": repo / "src/puma_research/nuclei_context.py",
            "nuclei_instance_targets": repo / "src/puma_research/nuclei_instance_targets.py",
            "path_identity": repo / "src/puma_research/path_identity.py",
            "provenance": repo / "src/puma_research/provenance.py",
            "provenance_v2": repo / "src/puma_research/provenance_v2.py",
            "protocol_registry": repo / "src/puma_research/protocol_registry.py",
        },
        physical_code,
    )
    code_manifest, code_fingerprint = _declare_snapshot_paths(
        physical_manifest,
        physical_root=physical_code,
        declared_root=declared_code,
    )
    files: dict[str, object] = {}
    gt_inputs: dict[str, object] = {}
    nodes = matched = corrected = false_positive = 0
    for sample_id in dev_ids:
        source_objects = read_multiple_polygons(
            prediction_path / f"{sample_id}_nuclei.json"
        )
        gt_path = gt_paths[sample_id]
        gt_objects = read_geojson(gt_path, collapse_track=1)
        arrays = build_dev_target_arrays(
            sample_id=sample_id,
            source_objects=source_objects,
            gt_objects=gt_objects,
            classes=classes,
            matching_radius=15.0,
        )
        filename = f"{sample_id}_targets.npz"
        physical = temporary / filename
        np.savez_compressed(physical, **arrays)
        files[sample_id] = {
            "path": str((output / filename).resolve(strict=False)),
            "sha256": sha256_path(physical),
            "rows": len(source_objects),
        }
        gt_inputs[sample_id] = {
            "path": str(gt_path),
            "sha256": sha256_path(gt_path),
        }
        keep = arrays["keep_target"].astype(bool)
        nodes += len(keep)
        matched += int(keep.sum())
        corrected += int((keep & ~arrays["base_correct"].astype(bool)).sum())
        false_positive += int((~keep).sum())
        print(f"{sample_id}: nodes={len(keep)} matched={int(keep.sum())}")
    metadata = {
        "schema_version": H2_DEV_TARGET_SCHEMA,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "score_scope": "fold0_nested_confirmation",
        "experimental_role": "development_target_materialization",
        "fold": 0,
        "track": 1,
        "matching_radius": 15.0,
        "confirmation_ground_truth_opened": False,
        "model_input_allowed": False,
        "oof_context_manifest_allowed": False,
        "samples": len(dev_ids),
        "sample_ids": dev_ids,
        "prepare_path": str(prepare_path),
        "prepare_sha256": sha256_path(prepare_path),
        "prepare_metadata_path": str((prepare_path / "prepare_metadata.json").resolve()),
        "prepare_metadata_sha256": sha256_path(prepare_path / "prepare_metadata.json"),
        "context_path": str(context_path),
        "context_sha256": sha256_path(context_path),
        "context_metadata_path": str((context_path / "feature_metadata.json").resolve()),
        "context_metadata_sha256": sha256_path(context_path / "feature_metadata.json"),
        "base_prediction_path": str(prediction_path),
        "base_prediction_sha256": context["prediction_sha256"],
        "fold_manifest_path": str(fold_manifest),
        "fold_manifest_sha256": context["fold_manifest_sha256"],
        "matcher_path": str((repo / "src/puma_research/nuclei_instance_targets.py").resolve()),
        "matcher_sha256": sha256_path(repo / "src/puma_research/nuclei_instance_targets.py"),
        "ground_truth_inputs": gt_inputs,
        "files": files,
        "counts": {
            "nodes": nodes,
            "matched": matched,
            "wrong_class_matches": corrected,
            "false_positive_nodes": false_positive,
        },
        "code_provenance_root": str(declared_code.resolve(strict=False)),
        "code_manifest": code_manifest,
        "code_fingerprint": code_fingerprint,
        "runtime_seconds": time.perf_counter() - started,
    }
    atomic_write_json(temporary / "target_metadata.json", metadata)
    validate_h2_dev_target_artifact(temporary, declared_target_dir=output)
    temporary.replace(output)
    validate_h2_dev_target_artifact(output)
    print(output / "target_metadata.json")


if __name__ == "__main__":
    main()
