from __future__ import annotations

import argparse
import json
from pathlib import Path

from puma_research.labels import TISSUE_ID_TO_NAME
from puma_research.protocol_registry import (
    PROTOCOL_VERSION,
    SCORE_SCOPES,
    EvaluationIdentity,
    ProtocolError,
    get_evaluator_spec,
    split_id_for_fold,
    validate_fold,
    validate_local_scope,
)
from puma_research.tissue_metrics import micro_tissue_with_support
try:
    from scripts.train_tissue import load_tissue_manifest
except ModuleNotFoundError:  # Direct script execution adds scripts/ to sys.path.
    from train_tissue import load_tissue_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--fold", type=int, required=True)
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
        evaluator = get_evaluator_spec("tissue")
        if tuple(TISSUE_ID_TO_NAME.values()) != evaluator.class_order:
            raise ProtocolError("tissue class order conflicts with registry")
        identity = EvaluationIdentity(
            score_scope=score_scope,
            aggregation_method=evaluator.aggregation_method,
            split_id=split_id_for_fold(fold),
            base_prediction_id=args.base_prediction_id,
        )
        identity.validate()
    except ProtocolError as exc:
        raise SystemExit(str(exc)) from exc

    valid = load_tissue_manifest(args.manifest)
    valid = valid[valid["fold"] == fold].copy()
    if valid.empty:
        raise SystemExit(f"No validation samples found for fold {fold}")

    pred_dir = Path(args.pred_dir)
    gt_masks: list[str] = []
    pred_masks: list[Path] = []
    missing: list[str] = []
    for row in valid.itertuples(index=False):
        pred_path = pred_dir / f"{row.sample_id}_tissue_mask.tif"
        if not pred_path.exists():
            missing.append(str(pred_path))
            continue
        gt_masks.append(row.tissue_mask)
        pred_masks.append(pred_path)
    if missing:
        raise SystemExit("Missing prediction files:\n" + "\n".join(missing))

    result = {
        "task": "tissue",
        "track": 1,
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
        "class_order": list(evaluator.class_order),
        "base_prediction_id": args.base_prediction_id,
        "fold": fold,
        "samples": len(gt_masks),
        "sample_ids": sorted(str(value) for value in valid["sample_id"].tolist()),
        "metrics": micro_tissue_with_support(
            gt_masks,
            pred_masks,
            {
                class_id: name
                for class_id, name in TISSUE_ID_TO_NAME.items()
                if class_id != 0
            },
        ),
    }

    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    try:
        with output_json.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(result, indent=2))
    except FileExistsError as exc:
        raise SystemExit(f"Refusing to overwrite existing report: {output_json}") from exc
    print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
