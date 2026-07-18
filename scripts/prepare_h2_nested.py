from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import time

import pandas as pd

from puma_research.h2_nested import (
    H2_PREPARE_SCHEMA,
    H2_SPLIT_SALT,
    H2_SPLIT_SCHEMA,
    H2_SPLIT_CSV_COLUMNS,
    build_nested_split,
    preflight_h2_output_paths,
    split_rows_frame,
    validate_h2_prepare_artifact,
)
from puma_research.nuclei_context import (
    NUCLEI_CONTEXT_SCHEMA,
    validate_nuclei_context_artifact_from_metadata,
)
from puma_research.provenance import atomic_write_json, canonical_sha256, sha256_path
from puma_research.provenance_v2 import snapshot_path_manifest


def _declare_snapshot_paths(
    manifest: dict[str, object], *, physical_root: Path, declared_root: Path
) -> tuple[dict[str, object], str]:
    entries = manifest.get("entries")
    if not isinstance(entries, list):
        raise ValueError("H2 prepare source manifest entries are invalid")
    declared_entries = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("H2 prepare source manifest entry is invalid")
        source = Path(str(entry["path"])).resolve(strict=False)
        relative = source.relative_to(physical_root.resolve(strict=False))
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
        description="Freeze the label-blind 28/14 H2 fold-0 nested split."
    )
    parser.add_argument("--context-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    started = time.perf_counter()
    context = Path(args.context_dir).resolve()
    output = Path(args.output_dir).resolve(strict=False)
    temporary = output.parent / f".{output.name}.{os.getpid()}.tmp"
    if output.exists() or temporary.exists():
        raise SystemExit("Refusing to overwrite H2 prepare artifact")
    preflight_h2_output_paths(
        output,
        temporary,
        input_paths=[context],
    )
    try:
        context_metadata = validate_nuclei_context_artifact_from_metadata(context)
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    if (
        context_metadata.get("schema_version") != NUCLEI_CONTEXT_SCHEMA
        or context_metadata.get("fold") != 0
        or context_metadata.get("track") != 1
    ):
        raise SystemExit("H2 prepare requires certified Track 1 fold-0 context")
    bound_context_field_pairs = {
        "checkpoint": ("checkpoint_path", "checkpoint_sha256"),
        "prediction": ("prediction_path", "prediction_sha256"),
        "tissue_posterior": ("tissue_posterior_path", "tissue_posterior_sha256"),
        "tissue_oof_manifest": ("tissue_oof_manifest_path", "tissue_oof_manifest_sha256"),
        "fold_manifest": ("fold_manifest_path", "fold_manifest_sha256"),
        "tissue_ground_truth_manifest": (
            "tissue_ground_truth_manifest_path",
            "tissue_ground_truth_manifest_sha256",
        ),
        "producer_ledger": ("producer_ledger_path", "producer_ledger_sha256"),
        "prediction_metadata": ("prediction_metadata_path", "prediction_metadata_sha256"),
        "mask_oof_manifest": ("mask_oof_manifest_path", "mask_oof_manifest_sha256"),
        "tissue_oof_audit_report": (
            "tissue_oof_audit_report_path",
            "tissue_oof_audit_report_sha256",
        ),
        "tissue_posterior_metadata": (
            "tissue_posterior_metadata_path",
            "tissue_posterior_metadata_sha256",
        ),
    }
    bound_context_inputs = {
        logical: {
            "path": str(Path(str(context_metadata[path_field])).resolve()),
            "sha256": str(context_metadata[hash_field]),
        }
        for logical, (path_field, hash_field) in bound_context_field_pairs.items()
    }
    preflight_h2_output_paths(
        output,
        temporary,
        input_paths=[context, *(value["path"] for value in bound_context_inputs.values())],
    )
    fold_manifest = Path(str(context_metadata["fold_manifest_path"])).resolve()
    if sha256_path(fold_manifest) != context_metadata.get("fold_manifest_sha256"):
        raise SystemExit("H2 prepare fold manifest changed after context validation")
    try:
        frame = pd.read_csv(fold_manifest, usecols=["sample_id", "fold"])
    except (OSError, UnicodeError, ValueError) as exc:
        raise SystemExit("H2 prepare cannot read authoritative sample IDs") from exc
    sample_ids = sorted(
        frame.loc[frame["fold"].astype(int) == 0, "sample_id"].astype(str).tolist()
    )
    if sample_ids != sorted(str(value) for value in context_metadata["sample_ids"]):
        raise SystemExit("H2 prepare sample IDs differ from certified context")
    try:
        rows = build_nested_split(sample_ids)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    temporary.mkdir(parents=True, exist_ok=False)
    physical_provenance = temporary / "provenance" / "code"
    declared_provenance = output / "provenance" / "code"
    repo = Path(__file__).resolve().parents[1]
    physical_manifest, _ = snapshot_path_manifest(
        {
            "prepare_h2_nested": Path(__file__),
            "geojson_io": repo / "src/puma_research/geojson_io.py",
            "h2_nested": repo / "src/puma_research/h2_nested.py",
            "instance_export": repo / "src/puma_research/instance_export.py",
            "labels": repo / "src/puma_research/labels.py",
            "nuclei_context": repo / "src/puma_research/nuclei_context.py",
            "path_identity": repo / "src/puma_research/path_identity.py",
            "protocol_registry": repo / "src/puma_research/protocol_registry.py",
            "provenance": repo / "src/puma_research/provenance.py",
            "provenance_v2": repo / "src/puma_research/provenance_v2.py",
        },
        physical_provenance,
    )
    code_manifest, code_fingerprint = _declare_snapshot_paths(
        physical_manifest,
        physical_root=physical_provenance,
        declared_root=declared_provenance,
    )
    split_csv = temporary / "split_manifest.csv"
    split_frame = split_rows_frame(rows)
    split_frame.to_csv(split_csv, index=False)
    split_payload = {
        "schema_version": H2_SPLIT_SCHEMA,
        "salt": H2_SPLIT_SALT,
        "digest_formula": "SHA256(UTF8(salt + NUL + sample_id))",
        "inner_digest_formula": "SHA256(UTF8(salt + NUL + inner + NUL + sample_id))",
        "stratum_formula": "sample_id_prefix_v1",
        "development_per_stratum": 14,
        "confirmation_per_stratum": 7,
        "inner_folds": 4,
        "source_sample_ids": sample_ids,
        "source_sample_ids_sha256": canonical_sha256(
            {"schema_version": H2_SPLIT_SCHEMA, "sample_ids": sample_ids}
        ),
        "rows": rows,
    }
    atomic_write_json(temporary / "split_manifest.json", split_payload)
    metadata = {
        "schema_version": H2_PREPARE_SCHEMA,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "score_scope": "fold0_nested_confirmation",
        "experimental_role": "label_blind_split_preparation",
        "ground_truth_nuclei_opened": False,
        "fold": 0,
        "track": 1,
        "samples": len(rows),
        "development_samples": sum(row["role"] == "development" for row in rows),
        "confirmation_samples": sum(row["role"] == "confirmation" for row in rows),
        "context_path": str(context),
        "context_sha256": sha256_path(context),
        "context_metadata_path": str((context / "feature_metadata.json").resolve()),
        "context_metadata_sha256": sha256_path(context / "feature_metadata.json"),
        "context_total_instances": context_metadata["total_instances"],
        "base_prediction_path": context_metadata["prediction_path"],
        "base_prediction_sha256": context_metadata["prediction_sha256"],
        "checkpoint_path": context_metadata["checkpoint_path"],
        "checkpoint_sha256": context_metadata["checkpoint_sha256"],
        "fold_manifest_path": str(fold_manifest),
        "fold_manifest_sha256": context_metadata["fold_manifest_sha256"],
        "bound_context_inputs": bound_context_inputs,
        "split_manifest_path": str((output / "split_manifest.json").resolve(strict=False)),
        "split_manifest_sha256": sha256_path(temporary / "split_manifest.json"),
        "split_csv_path": str((output / "split_manifest.csv").resolve(strict=False)),
        "split_csv_sha256": sha256_path(split_csv),
        "code_manifest": code_manifest,
        "code_fingerprint": code_fingerprint,
        "runtime_seconds": time.perf_counter() - started,
    }
    atomic_write_json(temporary / "prepare_metadata.json", metadata)
    if set(path.name for path in temporary.iterdir()) != {
        "prepare_metadata.json",
        "provenance",
        "split_manifest.csv",
        "split_manifest.json",
    }:
        raise SystemExit("H2 prepare temporary artifact is not closed-world")
    validate_h2_prepare_artifact(temporary, declared_prepare_dir=output)
    temporary.replace(output)
    validate_h2_prepare_artifact(output)
    print(output / "prepare_metadata.json")


if __name__ == "__main__":
    main()
