from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from puma_research.provenance import canonical_sha256, sha256_path
from puma_research.provenance_v2 import (
    LEDGER_V2_SCHEMA,
    read_experiment_ledger_v2,
)


LEDGER_V2_AUDIT_SCHEMA = "puma_experiment_ledger_v2_audit"


def build_ledger_v2_audit(path: str | Path) -> dict[str, object]:
    ledger = Path(path)
    errors: list[str] = []
    records = []
    try:
        records = read_experiment_ledger_v2(ledger, verify_paths=True)
    except Exception as exc:
        errors.append(str(exc))
    counts = Counter(record.record_type for record in records)
    training_by_id = {
        record.record_id: record
        for record in records
        if record.record_type == "training" and record.status == "completed"
    }
    end_to_end = sorted(
        {
            record.run_id
            for record in records
            if record.record_type == "evaluation"
            and record.status == "completed"
            and record.upstream_record_id in training_by_id
        }
    )
    facts: dict[str, object] = {
        "schema_version": LEDGER_V2_AUDIT_SCHEMA,
        "ledger_schema_version": LEDGER_V2_SCHEMA,
        "ledger_path": str(ledger),
        "ledger_sha256": sha256_path(ledger) if ledger.is_file() else None,
        "passed": not errors,
        "errors": sorted(set(errors)),
        "rows": len(records),
        "record_type_counts": dict(sorted(counts.items())),
        "record_ids": [record.record_id for record in records],
        "run_ids": sorted({record.run_id for record in records}),
        "end_to_end_run_ids": end_to_end,
        "training_blank_prediction_fields_are_end_to_end_evidence": False,
    }
    facts["audit_fingerprint"] = canonical_sha256(facts)
    return facts


def write_audit_exclusive(path: str | Path, payload: dict[str, object]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ledger-v2", required=True)
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args(argv)
    payload = build_ledger_v2_audit(args.ledger_v2)
    write_audit_exclusive(args.output_json, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
