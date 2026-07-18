from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from puma_research.geojson_io import read_geojson, read_multiple_polygons
from puma_research.metrics import confusion_matrix_by_centroid
from puma_research.official_evaluator_adapter import (
    DIAGNOSTIC_SCHEMA,
    aggregate_nuclei_report_results,
    diagnostic_error_by_tissue,
    evaluate_nuclei_payload,
    load_exact_reference_coverage,
)
from puma_research.protocol_registry import (
    NUCLEI_CENTROID_MATCHING_RADIUS_PIXELS,
    PROTOCOL_VERSION,
    SCORE_SCOPES,
    AggregationMethod,
    EvaluationIdentity,
    ProtocolError,
    get_evaluator_spec,
    split_id_for_fold,
    validate_fold,
    validate_local_scope,
    validate_nuclei_distance_threshold,
)


def _multiple_polygons_payload(objects: list[object]) -> dict[str, object]:
    return {
        "type": "Multiple polygons",
        "polygons": [
            {
                "name": obj.label,
                "score": float(obj.score),
                "path_points": [
                    [float(x), float(y), 0.0] for x, y in obj.points
                ],
            }
            for obj in objects
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        default="data/processed/tissue_masks/manifest_with_masks.csv",
    )
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--track", type=int, choices=[1, 2], required=True)
    parser.add_argument(
        "--distance-threshold",
        type=float,
        default=NUCLEI_CENTROID_MATCHING_RADIUS_PIXELS,
    )
    parser.add_argument(
        "--score-scope",
        choices=SCORE_SCOPES,
        required=True,
    )
    parser.add_argument("--base-prediction-id", required=True)
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()

    try:
        fold = validate_fold(args.fold)
        score_scope = validate_local_scope(args.score_scope)
        evaluator = get_evaluator_spec("nuclei", track=args.track)
        distance_threshold = validate_nuclei_distance_threshold(
            args.distance_threshold
        )
        identity = EvaluationIdentity(
            score_scope=score_scope,
            aggregation_method=evaluator.aggregation_method,
            split_id=split_id_for_fold(fold),
            base_prediction_id=args.base_prediction_id,
        )
        identity.validate()
    except ProtocolError as exc:
        raise SystemExit(str(exc)) from exc
    classes = list(evaluator.class_order)
    valid = pd.read_csv(args.manifest)
    valid = valid[valid["fold"] == fold].copy()
    if valid.empty:
        raise SystemExit(f"No validation samples found for fold {fold}")
    if "tissue_mask" not in valid.columns:
        raise SystemExit(
            "Nuclei evaluation requires ground-truth tissue_mask for the "
            "evaluation-only diagnostic_error_by_tissue"
        )
    valid = valid.sort_values("sample_id", kind="stable")
    exact_reference_coverage = load_exact_reference_coverage(Path(".").resolve(), args.track)

    pred_dir = Path(args.pred_dir)
    roi_results = []
    confusion = np.zeros((len(classes), len(classes)), dtype=np.int64)
    missing: list[str] = []
    diagnostics: list[dict[str, object]] = []
    for row in valid.itertuples(index=False):
        pred_path = pred_dir / f"{row.sample_id}_nuclei.json"
        if not pred_path.exists():
            missing.append(str(pred_path))
            continue
        gt_objects = read_geojson(row.nuclei_geojson, collapse_track=args.track)
        pred_objects = read_multiple_polygons(pred_path)
        gt_payload = _multiple_polygons_payload(gt_objects)
        pred_payload = _multiple_polygons_payload(pred_objects)
        adapter_result = evaluate_nuclei_payload(
            track=args.track,
            sample_id=str(row.sample_id),
            ground_truth_payload=gt_payload,
            prediction_payload=pred_payload,
            exact_reference_coverage=exact_reference_coverage,
        )
        roi_results.append(adapter_result)
        with Image.open(row.tissue_mask) as image:
            tissue_mask = np.asarray(image).copy()
        diagnostics.append(
            diagnostic_error_by_tissue(
                sample_id=str(row.sample_id),
                track=args.track,
                ground_truth_payload=gt_payload,
                prediction_payload=pred_payload,
                ground_truth_tissue_mask=tissue_mask,
                evaluation_result=adapter_result,
            )
        )
        confusion += confusion_matrix_by_centroid(
            gt_objects,
            pred_objects,
            classes,
            distance_threshold,
        )
    if missing:
        raise SystemExit("Missing prediction files:\n" + "\n".join(missing))
    headline = aggregate_nuclei_report_results(roi_results, classes)

    result = {
        "task": "nuclei",
        "protocol_version": PROTOCOL_VERSION,
        "score_scope": score_scope.value,
        "split_id": identity.split_id,
        "aggregation_method": evaluator.aggregation_method.value,
        "evaluator_revision": evaluator.evaluator_revision,
        "metric_schema_version": evaluator.metric_schema_version,
        "label_schema_version": evaluator.label_schema_version,
        "upstream_repository_url": evaluator.repository_url,
        "upstream_commit": evaluator.upstream_commit,
        "evaluator_source_sha256": evaluator.source_sha256,
        "exact_reference_trace_checked": False,
        "exact_reference_coverage": dict(exact_reference_coverage),
        "base_prediction_id": args.base_prediction_id,
        "fold": fold,
        "track": args.track,
        "classes": classes,
        "class_order": classes,
        "distance_threshold": distance_threshold,
        "samples": len(roi_results),
        "sample_ids": sorted(str(value) for value in valid["sample_id"].tolist()),
        evaluator.aggregation_method.value: headline[
            evaluator.aggregation_method.value
        ],
        AggregationMethod.AGGREGATE_COUNTS.value: headline[
            AggregationMethod.AGGREGATE_COUNTS.value
        ],
        "confusion_matrix": confusion.tolist(),
        "diagnostic_error_by_tissue_schema_version": DIAGNOSTIC_SCHEMA,
        "diagnostic_error_by_tissue": {
            "schema_version": DIAGNOSTIC_SCHEMA,
            "evaluation_only": True,
            "model_input_allowed": False,
            "oof_context_manifest_allowed": False,
            "per_sample": diagnostics,
        },
        "per_sample": [
            {
                "sample_id": item["sample_id"],
                "counts": item["counts"],
                "scores": item["scores"],
                "active_classes": list(item["active_classes"]),
            }
            for item in roi_results
        ],
    }
    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    try:
        with output_json.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(result, indent=2))
    except FileExistsError as exc:
        raise SystemExit(f"Refusing to overwrite existing report: {output_json}") from exc
    print(json.dumps(result[evaluator.aggregation_method.value], indent=2))


if __name__ == "__main__":
    main()
