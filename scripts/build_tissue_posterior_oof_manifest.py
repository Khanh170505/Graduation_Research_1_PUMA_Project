from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from puma_research.oof_producer import load_verified_oof_manifest
from puma_research.oof_tissue_posterior import build_tissue_posterior_oof_record
from puma_research.provenance import atomic_write_json


def build_posterior_manifest_from_spec(value: object) -> list[dict[str, object]]:
    if not isinstance(value, dict) or set(value) != {
        "mask_oof_manifest",
        "posteriors",
    }:
        raise ValueError("posterior OOF producer spec keys mismatch")
    mask_manifest = value["mask_oof_manifest"]
    producers = value["posteriors"]
    if not isinstance(mask_manifest, str) or not mask_manifest.strip():
        raise ValueError("mask_oof_manifest must be non-empty")
    if not isinstance(producers, list) or not producers:
        raise ValueError("posteriors must be a non-empty list")
    mask_records = load_verified_oof_manifest(mask_manifest)
    result = []
    seen_folds: set[int] = set()
    for index, producer in enumerate(producers):
        if not isinstance(producer, dict) or set(producer) != {
            "fold",
            "posterior_path",
        }:
            raise ValueError(f"posterior producer {index} keys mismatch")
        fold = producer["fold"]
        if type(fold) is not int or fold not in range(5) or fold in seen_folds:
            raise ValueError("posterior producer fold must be unique in range 0-4")
        seen_folds.add(fold)
        fold_masks = [record for record in mask_records if record.heldout_fold == fold]
        result.append(
            asdict(
                build_tissue_posterior_oof_record(
                    fold_masks,
                    posterior_path=str(producer["posterior_path"]),
                )
            )
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Materialize posterior OOF records anchored to mask OOF v3."
    )
    parser.add_argument("--producer-spec", required=True)
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()
    output = Path(args.output_json)
    if output.exists():
        raise SystemExit(
            f"Refusing to overwrite existing posterior OOF manifest: {output}"
        )
    try:
        spec = json.loads(Path(args.producer_spec).read_text(encoding="utf-8"))
        payload = build_posterior_manifest_from_spec(spec)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    atomic_write_json(output, payload)
    print(output)


if __name__ == "__main__":
    main()
