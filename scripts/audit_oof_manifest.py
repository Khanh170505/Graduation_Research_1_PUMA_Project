from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from puma_research.oof import (
    OOFAuditReport,
    audit_oof_records,
    canonical_path_identity,
    load_oof_manifest,
)
from puma_research.oof_producer import (
    VERIFIED_OOF_SCHEMA,
    VerifiedOOFAuditReport,
    audit_verified_oof_records,
    load_verified_oof_manifest,
)


_FOLDS_REQUIRED_COLUMNS = (
    "sample_id",
    "fold",
    "tissue_geojson",
    "nuclei_geojson",
)
_TISSUE_REQUIRED_COLUMNS = (
    "sample_id",
    "tissue_mask",
    "tissue_geojson",
    "nuclei_geojson",
)


def _read_csv_with_required_columns(
    path: str | Path, label: str, required_columns: tuple[str, ...]
) -> pd.DataFrame:
    manifest_path = Path(path)
    try:
        frame = pd.read_csv(
            manifest_path,
            dtype=object,
            keep_default_na=False,
        )
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError(f"cannot read {label} {manifest_path}: {exc}") from exc
    missing = sorted(set(required_columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{label} missing required columns: {missing}")
    return frame


def _canonical_manifest_path(
    value: object, *, label: str, row_index: object, column: str
) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(
            f"{label} row {row_index} column {column} must be a non-empty path string"
        )
    if "\0" in value:
        raise ValueError(
            f"{label} row {row_index} column {column} contains an embedded NUL"
        )
    try:
        return canonical_path_identity(value)
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"{label} row {row_index} column {column} has an invalid path: {exc}"
        ) from exc


def load_ground_truth_sources(
    folds_csv: str | Path, tissue_manifest: str | Path
) -> tuple[dict[str, int], list[str]]:
    folds = _read_csv_with_required_columns(
        folds_csv, "folds manifest", _FOLDS_REQUIRED_COLUMNS
    )
    tissue = _read_csv_with_required_columns(
        tissue_manifest, "tissue manifest", _TISSUE_REQUIRED_COLUMNS
    )

    authoritative_folds: dict[str, int] = {}
    for row_index, row in folds.iterrows():
        sample_id = row["sample_id"]
        if type(sample_id) is not str or not sample_id.strip():
            raise ValueError(
                f"folds manifest row {row_index} column sample_id must be a non-empty string"
            )
        fold_value = row["fold"]
        if type(fold_value) is not str or re.fullmatch(r"[0-4]", fold_value) is None:
            raise ValueError(
                f"folds manifest row {row_index} column fold must be a plain "
                "integer in supported range 0-4"
            )
        fold = int(fold_value)
        if sample_id in authoritative_folds:
            previous_fold = authoritative_folds[sample_id]
            if previous_fold == fold:
                raise ValueError(
                    f"folds manifest duplicate sample_id {sample_id!r}"
                )
            raise ValueError(
                f"folds manifest conflicting folds for sample_id {sample_id!r}: "
                f"{previous_fold} and {fold}"
            )
        authoritative_folds[sample_id] = fold

    forbidden: set[str] = set()
    for label, frame, columns in (
        ("folds manifest", folds, ("tissue_geojson", "nuclei_geojson")),
        (
            "tissue manifest",
            tissue,
            ("tissue_mask", "tissue_geojson", "nuclei_geojson"),
        ),
    ):
        for row_index, row in frame.iterrows():
            for column in columns:
                forbidden.add(
                    _canonical_manifest_path(
                        row[column],
                        label=label,
                        row_index=row_index,
                        column=column,
                    )
                )
    return authoritative_folds, sorted(forbidden, key=str)


def _write_report(
    output_json: Path, report: OOFAuditReport | VerifiedOOFAuditReport
) -> None:
    output_json.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report.to_dict(), indent=2) + "\n"
    try:
        with output_json.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
    except FileExistsError:
        raise SystemExit(f"Refusing to overwrite existing OOF audit: {output_json}")
    print(payload, end="")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--folds-csv", default="data/processed/folds.csv")
    parser.add_argument(
        "--tissue-manifest",
        default="data/processed/tissue_masks/manifest_with_masks.csv",
    )
    parser.add_argument(
        "--allowed-prediction-root",
        action="append",
        help="Allowed root for prediction and prediction-metadata artifacts; repeatable.",
    )
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()

    try:
        raw = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        is_verified = (
            isinstance(raw, list)
            and bool(raw)
            and isinstance(raw[0], dict)
            and raw[0].get("schema_version") == VERIFIED_OOF_SCHEMA
        )
        roots = (
            ["predictions"]
            if args.allowed_prediction_root is None
            else args.allowed_prediction_root
        )
        if is_verified:
            authoritative_folds, forbidden_sources = load_ground_truth_sources(
                args.folds_csv, args.tissue_manifest
            )
            report = audit_verified_oof_records(
                load_verified_oof_manifest(args.manifest),
                authoritative_sample_folds=authoritative_folds,
                allowed_prediction_roots=roots,
                forbidden_source_paths=forbidden_sources,
            )
        else:
            authoritative_folds, forbidden_sources = load_ground_truth_sources(
                args.folds_csv, args.tissue_manifest
            )
            records = load_oof_manifest(args.manifest)
            report = audit_oof_records(
                records,
                authoritative_folds,
                allowed_prediction_roots=roots,
                forbidden_source_paths=forbidden_sources,
            )
    except json.JSONDecodeError as exc:
        report = OOFAuditReport(
            passed=False,
            records=0,
            unique_samples=0,
            authoritative_fold_mapping_used=False,
            authoritative_fold_mapping_size=0,
            authoritative_fold_matches=0,
            errors=[f"OOF audit input error: invalid JSON: {exc}"],
        )
    except (OSError, UnicodeError, ValueError) as exc:
        report = OOFAuditReport(
            passed=False,
            records=0,
            unique_samples=0,
            authoritative_fold_mapping_used=False,
            authoritative_fold_mapping_size=0,
            authoritative_fold_matches=0,
            errors=[f"OOF audit input error: {exc}"],
        )

    _write_report(Path(args.output_json), report)
    raise SystemExit(0 if report.passed else 2)


if __name__ == "__main__":
    main()
