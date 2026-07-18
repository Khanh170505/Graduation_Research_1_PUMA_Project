"""Prospective composite nuclei producer checkpoint contract."""

from __future__ import annotations

from collections.abc import Mapping

from .labels import get_track_spec
from .provenance import canonical_sha256
from .protocol_registry import (
    PROTOCOL_VERSION,
    ProtocolError,
    resolve_trusted_heldout_fold,
    validate_fold,
)


NUCLEI_COMPOSITE_CHECKPOINT_SCHEMA = "puma_nuclei_composite_checkpoint_v1"


def validate_nuclei_composite_checkpoint(
    checkpoint: object,
    *,
    requested_fold: int,
    requested_track: int,
    require_oof_eligible: bool = True,
) -> str:
    """Fail closed unless detector and classifier share one trusted lineage."""

    if not isinstance(checkpoint, Mapping):
        raise ValueError("nuclei composite checkpoint must be a mapping")
    if checkpoint.get("producer_schema_version") != NUCLEI_COMPOSITE_CHECKPOINT_SCHEMA:
        raise ValueError("nuclei composite checkpoint schema mismatch")
    for field in ("run_id", "training_record_id", "config_sha256", "split_id"):
        value = checkpoint.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"nuclei composite checkpoint {field} is invalid")
    for field in ("detector_model", "classifier_model"):
        value = checkpoint.get(field)
        if not isinstance(value, Mapping) or not value:
            raise ValueError(f"nuclei composite checkpoint {field} is invalid")
    for field in ("detector_image_size", "crop_size"):
        value = checkpoint.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"nuclei composite checkpoint {field} is invalid")
    effective = checkpoint.get("effective_config")
    if not isinstance(effective, dict):
        raise ValueError("nuclei composite checkpoint effective_config is invalid")
    config_sha = canonical_sha256(effective)
    if checkpoint.get("config_sha256") != config_sha:
        raise ValueError("nuclei composite checkpoint config_sha256 mismatch")
    try:
        fold = validate_fold(requested_fold, "requested fold")
        heldout = resolve_trusted_heldout_fold(checkpoint)
    except ProtocolError as exc:
        raise ValueError(f"nuclei composite checkpoint fold binding is invalid: {exc}") from exc
    if heldout != fold:
        raise ValueError("requested fold differs from nuclei composite checkpoint fold")
    if checkpoint.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("nuclei composite checkpoint protocol version mismatch")
    if checkpoint.get("task") != "nuclei":
        raise ValueError("nuclei composite checkpoint task mismatch")
    track = checkpoint.get("track")
    if isinstance(track, bool) or not isinstance(track, int) or track not in (1, 2):
        raise ValueError("nuclei composite checkpoint track is invalid")
    if track != 1 or requested_track != 1 or track != requested_track:
        raise ValueError("requested track differs from nuclei composite checkpoint track")
    cli = effective.get("cli")
    if (
        not isinstance(cli, dict)
        or cli.get("fold") != fold
        or cli.get("track") != track
        or effective.get("track") != track
    ):
        raise ValueError("nuclei composite checkpoint effective fold/track mismatch")
    if (
        effective.get("schema_version")
        != "puma_nuclei_composite_effective_config_v1"
        or effective.get("protocol_version") != PROTOCOL_VERSION
        or effective.get("task") != "nuclei"
        or effective.get("heldout_fold") != fold
        or effective.get("split_id") != checkpoint.get("split_id")
        or effective.get("base_prediction_id") != checkpoint.get("run_id")
        or checkpoint.get("training_record_id")
        != f"{checkpoint.get('run_id')}:training"
    ):
        raise ValueError("nuclei composite checkpoint effective identity mismatch")
    classes = list(get_track_spec(track).nuclei_classes)
    if checkpoint.get("classes") != classes or effective.get("classes") != classes:
        raise ValueError("nuclei composite checkpoint classes mismatch")
    expected_training_folds = sorted(set(range(5)) - {fold})
    if (
        checkpoint.get("selection_policy") != "fixed_epochs_no_outer_fold"
        or effective.get("selection_policy") != "fixed_epochs_no_outer_fold"
    ):
        raise ValueError("nuclei composite checkpoint selection_policy mismatch")
    if (
        checkpoint.get("outer_fold_labels_used_during_training") is not False
        or effective.get("outer_fold_labels_used_during_training") is not False
    ):
        raise ValueError("nuclei composite checkpoint uses outer fold labels")
    if (
        checkpoint.get("training_folds") != expected_training_folds
        or effective.get("training_folds") != expected_training_folds
    ):
        raise ValueError("nuclei composite checkpoint training_folds mismatch")
    checkpoint_oof = checkpoint.get("oof_eligible")
    effective_oof = effective.get("oof_eligible")
    if not isinstance(checkpoint_oof, bool) or checkpoint_oof != effective_oof:
        raise ValueError("nuclei composite checkpoint OOF eligibility mismatch")
    if require_oof_eligible and checkpoint_oof is not True:
        raise ValueError("nuclei composite checkpoint is not OOF eligible")
    inference_policy = checkpoint.get("inference_policy")
    if not isinstance(inference_policy, dict) or effective.get(
        "inference_policy"
    ) != inference_policy:
        raise ValueError("nuclei composite checkpoint inference_policy mismatch")
    if set(inference_policy) != {
        "threshold",
        "min_distance",
        "polygon_radius",
        "min_class_score",
        "class_thresholds",
    }:
        raise ValueError("nuclei composite checkpoint inference_policy schema mismatch")
    for field in ("threshold", "polygon_radius", "min_class_score"):
        value = inference_policy[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("nuclei composite checkpoint inference_policy value mismatch")
    if not 0.0 <= float(inference_policy["threshold"]) <= 1.0:
        raise ValueError("nuclei composite checkpoint inference threshold mismatch")
    if not 0.0 <= float(inference_policy["min_class_score"]) <= 1.0:
        raise ValueError("nuclei composite checkpoint minimum class score mismatch")
    if float(inference_policy["polygon_radius"]) <= 0.0:
        raise ValueError("nuclei composite checkpoint polygon radius mismatch")
    distance = inference_policy["min_distance"]
    if isinstance(distance, bool) or not isinstance(distance, int) or distance < 1:
        raise ValueError("nuclei composite checkpoint minimum distance mismatch")
    if not isinstance(inference_policy["class_thresholds"], str):
        raise ValueError("nuclei composite checkpoint class thresholds mismatch")
    resolved = effective.get("resolved_model")
    if not isinstance(resolved, dict) or any(
        not isinstance(resolved.get(field), str) or not resolved.get(field)
        for field in ("model_name", "encoder_name", "encoder_weights")
    ):
        raise ValueError("nuclei composite checkpoint resolved_model is invalid")
    return config_sha
