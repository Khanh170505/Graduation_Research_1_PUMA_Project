"""Fully bound, recomputable tissue promotion evidence."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Iterable, Mapping

from .gates import evaluate_tissue_gate
from .path_identity import same_path
from .provenance import canonical_sha256, sha256_path


GATE_V2_SCHEMA = "puma_tissue_gate_v2"
BOUND_REPORT_V3_SCHEMA = "puma_bound_protocol_report_v3"
GATE_IMPLEMENTATION_ID = "puma_research.gate_v2:strict_recompute_v1"

_COMPARISON_FIELDS = (
    "task",
    "track",
    "protocol_version",
    "score_scope",
    "split_id",
    "fold",
    "aggregation_method",
    "evaluator_revision",
    "evaluator_source_sha256",
    "metric_schema_version",
    "label_schema_version",
    "samples",
    "sample_ids",
    "sample_ids_sha256",
)


def _object(path: Path, label: str) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is invalid JSON") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _load_bound(path_value: str | Path, role: str) -> tuple[Path, dict[str, object]]:
    path = Path(path_value).resolve(strict=False)
    if not path.is_file():
        raise ValueError(f"{role} bound report does not exist")
    report = _object(path, f"{role} bound report")
    if report.get("schema_version") != BOUND_REPORT_V3_SCHEMA:
        raise ValueError(f"{role} bound report must use {BOUND_REPORT_V3_SCHEMA}")
    missing = [field for field in _COMPARISON_FIELDS if field not in report]
    if missing:
        raise ValueError(f"{role} bound report identity is incomplete: {missing}")
    sample_ids = report.get("sample_ids")
    if (
        not isinstance(sample_ids, list)
        or not sample_ids
        or any(not isinstance(value, str) or not value for value in sample_ids)
        or sample_ids != sorted(set(sample_ids))
    ):
        raise ValueError(f"{role} bound report sample_ids are invalid")
    expected_sample_hash = canonical_sha256(
        {
            "schema_version": "puma_bound_protocol_sample_ids_v1",
            "sample_ids": sample_ids,
        }
    )
    if report.get("sample_ids_sha256") != expected_sample_hash:
        raise ValueError(f"{role} bound report sample_ids hash mismatch")
    for field in ("upstream_training", "checkpoint", "predictions", "original_report"):
        if not isinstance(report.get(field), dict):
            raise ValueError(f"{role} bound report {field} identity is missing")
    metric_payload = report.get("metric_payload")
    if not isinstance(metric_payload, dict) or not isinstance(
        metric_payload.get("metrics"), dict
    ):
        raise ValueError(f"{role} bound report tissue metric payload is missing")
    return path, report


def _finite_score(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric")
    score = float(value)
    if not math.isfinite(score):
        raise ValueError(f"{label} must be finite")
    return score


def _report_reference(path: Path, report: Mapping[str, object]) -> dict[str, object]:
    return {
        "path": str(path),
        "sha256": sha256_path(path),
        "schema_version": report["schema_version"],
        "base_prediction_id": report.get("base_prediction_id"),
        "upstream_training": report["upstream_training"],
        "checkpoint": report["checkpoint"],
        "predictions": report["predictions"],
        "original_report": report["original_report"],
    }


def build_tissue_gate_v2(
    *,
    baseline_bound_report_path: str | Path,
    candidate_bound_report_path: str | Path,
    rare_classes: Iterable[str],
    min_gain: float = 0.03,
    created_at_utc: str | None = None,
) -> dict[str, object]:
    baseline_path, baseline = _load_bound(baseline_bound_report_path, "baseline")
    candidate_path, candidate = _load_bound(candidate_bound_report_path, "candidate")
    if same_path(baseline_path, candidate_path):
        raise ValueError("baseline and candidate bound reports must be distinct")
    for field in _COMPARISON_FIELDS:
        if baseline.get(field) != candidate.get(field):
            raise ValueError(f"baseline/candidate {field} identity mismatch")
    if baseline.get("task") != "tissue":
        raise ValueError("tissue gate-v2 requires tissue bound reports")

    rare = tuple(rare_classes)
    if not rare or any(not isinstance(value, str) or not value for value in rare):
        raise ValueError("rare_classes must contain non-empty class names")
    if len(set(rare)) != len(rare):
        raise ValueError("rare_classes must be unique")
    minimum = _finite_score(min_gain, "minimum gain")
    baseline_metrics = baseline["metric_payload"]["metrics"]  # type: ignore[index]
    candidate_metrics = candidate["metric_payload"]["metrics"]  # type: ignore[index]
    decision = evaluate_tissue_gate(
        baseline_metrics, candidate_metrics, rare, minimum  # type: ignore[arg-type]
    )
    before = _finite_score(
        baseline_metrics.get("average_micro_dice"), "baseline primary score"  # type: ignore[union-attr]
    )
    after = _finite_score(
        candidate_metrics.get("average_micro_dice"), "candidate primary score"  # type: ignore[union-attr]
    )
    comparison_identity = {field: baseline[field] for field in _COMPARISON_FIELDS}
    source_path = Path(__file__).resolve()
    decision_payload = asdict(decision)
    decision_payload["present_rare_classes"] = list(decision.present_rare_classes)
    decision_payload["absent_rare_classes"] = list(decision.absent_rare_classes)
    return {
        "schema_version": GATE_V2_SCHEMA,
        "created_at_utc": created_at_utc or datetime.now(timezone.utc).isoformat(),
        "gate_implementation": {
            "identity": GATE_IMPLEMENTATION_ID,
            "source_path": str(source_path),
            "source_sha256": sha256_path(source_path),
            "decision_schema": "puma_tissue_gate_decision_v1",
        },
        "baseline_bound_report": _report_reference(baseline_path, baseline),
        "candidate_bound_report": _report_reference(candidate_path, candidate),
        "comparison_identity": comparison_identity,
        "primary_metric": {
            "name": "average_micro_dice",
            "baseline_score": before,
            "candidate_score": after,
        },
        "per_class_support": {
            name: {
                "baseline": baseline_metrics["per_class"][name],  # type: ignore[index]
                "candidate": candidate_metrics["per_class"][name],  # type: ignore[index]
            }
            for name in rare
        },
        "thresholds": {
            "minimum_absolute_gain": minimum,
            "rare_classes": list(rare),
            "rare_class_requirement": "candidate_mean_gte_baseline_mean",
            "absent_class_behavior": "exclude_when_absent_in_both_support-identical_reports",
        },
        "recomputed": {
            "gain": after - before,
            "rare_mean_before": decision.rare_mean_before,
            "rare_mean_after": decision.rare_mean_after,
            "present_rare_classes": list(decision.present_rare_classes),
            "absent_rare_classes": list(decision.absent_rare_classes),
        },
        "decision": decision_payload,
    }


def validate_tissue_gate_v2(
    payload: object,
    *,
    expected_baseline_bound_report_path: str | Path | None = None,
    expected_candidate_bound_report_path: str | Path | None = None,
) -> dict[str, object]:
    if not isinstance(payload, dict) or payload.get("schema_version") != GATE_V2_SCHEMA:
        raise ValueError("gate-v2 schema mismatch")
    baseline_ref = payload.get("baseline_bound_report")
    candidate_ref = payload.get("candidate_bound_report")
    if not isinstance(baseline_ref, dict) or not isinstance(candidate_ref, dict):
        raise ValueError("gate-v2 bound report identities are missing")
    baseline_path = baseline_ref.get("path")
    candidate_path = candidate_ref.get("path")
    if not isinstance(baseline_path, str) or not isinstance(candidate_path, str):
        raise ValueError("gate-v2 bound report paths are invalid")
    if expected_baseline_bound_report_path is not None and not same_path(
        baseline_path, expected_baseline_bound_report_path
    ):
        raise ValueError("gate-v2 baseline bound report path mismatch")
    if expected_candidate_bound_report_path is not None and not same_path(
        candidate_path, expected_candidate_bound_report_path
    ):
        raise ValueError("gate-v2 candidate bound report path mismatch")
    thresholds = payload.get("thresholds")
    if not isinstance(thresholds, dict):
        raise ValueError("gate-v2 thresholds are missing")
    rare = thresholds.get("rare_classes")
    minimum = thresholds.get("minimum_absolute_gain")
    if not isinstance(rare, list):
        raise ValueError("gate-v2 rare classes are invalid")
    expected = build_tissue_gate_v2(
        baseline_bound_report_path=baseline_path,
        candidate_bound_report_path=candidate_path,
        rare_classes=rare,
        min_gain=minimum,  # type: ignore[arg-type]
        created_at_utc=str(payload.get("created_at_utc", "")),
    )
    if payload != expected:
        raise ValueError("gate-v2 recomputation mismatch")
    return expected
