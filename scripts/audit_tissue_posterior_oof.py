from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from puma_research.oof_producer import load_verified_oof_manifest
from puma_research.oof_tissue_posterior import (
    audit_tissue_posterior_oof_records,
    load_tissue_posterior_oof_manifest,
)
from scripts.audit_oof_manifest import load_ground_truth_sources


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit tissue posterior OOF against certified mask OOF v3."
    )
    parser.add_argument("--posterior-manifest", required=True)
    parser.add_argument("--mask-oof-manifest", required=True)
    parser.add_argument("--folds-csv", default="data/processed/folds.csv")
    parser.add_argument(
        "--tissue-manifest",
        default="data/processed/tissue_masks/manifest_with_masks.csv",
    )
    parser.add_argument("--allowed-mask-root", action="append", required=True)
    parser.add_argument("--allowed-posterior-root", action="append", required=True)
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()

    output = Path(args.output_json)
    if output.exists():
        raise SystemExit(f"Refusing to overwrite existing posterior OOF audit: {output}")
    try:
        folds, forbidden = load_ground_truth_sources(
            args.folds_csv, args.tissue_manifest
        )
        frame = pd.read_csv(args.tissue_manifest)
        if not {"sample_id", "image"} <= set(frame.columns):
            raise ValueError("tissue manifest requires sample_id and image columns")
        image_paths = dict(zip(frame["sample_id"].astype(str), frame["image"].astype(str)))
        report = audit_tissue_posterior_oof_records(
            load_tissue_posterior_oof_manifest(args.posterior_manifest),
            mask_oof_records=load_verified_oof_manifest(args.mask_oof_manifest),
            authoritative_sample_folds=folds,
            authoritative_image_paths=image_paths,
            allowed_mask_roots=args.allowed_mask_root,
            allowed_posterior_roots=args.allowed_posterior_root,
            forbidden_source_paths=forbidden,
        )
    except (OSError, UnicodeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report.to_dict(), indent=2))
    raise SystemExit(0 if report.passed else 2)


if __name__ == "__main__":
    main()
