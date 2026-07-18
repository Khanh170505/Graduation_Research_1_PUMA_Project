from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from puma_research.oof_producer import build_verified_oof_records
from puma_research.provenance import atomic_write_json


def build_manifest_from_spec(value: object) -> list[dict[str, object]]:
    if not isinstance(value, dict):
        raise ValueError("OOF producer spec must be a JSON object")
    expected = {"producer_ledger_path", "consumer_task", "producers"}
    if set(value) != expected:
        raise ValueError("OOF producer spec keys mismatch")
    ledger = value["producer_ledger_path"]
    consumer = value["consumer_task"]
    producers = value["producers"]
    if not isinstance(ledger, str) or not ledger.strip():
        raise ValueError("producer_ledger_path must be non-empty")
    if not isinstance(consumer, str) or not consumer.strip():
        raise ValueError("consumer_task must be non-empty")
    if not isinstance(producers, list) or not producers:
        raise ValueError("producers must be a non-empty list")
    records = []
    for index, producer in enumerate(producers):
        if not isinstance(producer, dict) or set(producer) != {
            "producer_record_id",
            "checkpoint_path",
            "prediction_path",
        }:
            raise ValueError(f"producer {index} keys mismatch")
        records.extend(
            build_verified_oof_records(
                producer_ledger_path=ledger,
                producer_record_id=str(producer["producer_record_id"]),
                checkpoint_path=str(producer["checkpoint_path"]),
                prediction_path=str(producer["prediction_path"]),
                consumer_task=consumer,
            )
        )
    sample_ids = [record.sample_id for record in records]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("OOF producer spec creates duplicate sample IDs")
    return [asdict(record) for record in records]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Materialize immutable per-sample verified OOF v3 records."
    )
    parser.add_argument("--producer-spec", required=True)
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()

    output = Path(args.output_json)
    if output.exists():
        raise SystemExit(f"Refusing to overwrite existing OOF manifest: {output}")
    try:
        spec = json.loads(Path(args.producer_spec).read_text(encoding="utf-8"))
        payload = build_manifest_from_spec(spec)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    atomic_write_json(output, payload)
    print(output)


if __name__ == "__main__":
    main()
