from __future__ import annotations

from copy import deepcopy

import pytest

from puma_research.labels import TISSUE_ID_TO_NAME, TRACK1_NUCLEI, TRACK2_NUCLEI
from puma_research.provenance import canonical_sha256
from puma_research.protocol_registry import (
    AGGREGATION_IDENTITIES,
    FOLD_ASSIGNMENT_ID,
    FOLD_SEED,
    LOCAL_EVALUATOR_ALLOWED_SCOPES,
    NUCLEI_CENTROID_MATCHING_RADIUS_PIXELS,
    PROTOCOL_VERSION,
    SCORE_SCOPES,
    SUPPORTED_PROTOCOL_IDENTITIES,
    VALID_FOLDS,
    AggregationMethod,
    ProtocolError,
    ScoreScope,
    get_evaluator_spec,
    get_oof_producer_spec,
    resolve_trusted_heldout_fold,
    split_id_for_fold,
    validate_fold,
    validate_local_scope,
    validate_nuclei_distance_threshold,
)


def _effective_config(fold: object = 0) -> dict[str, object]:
    return {
        "cli": {"fold": fold},
        "resolved_model": {
            "model_name": "tiny_unet",
            "encoder_name": "tiny_unet_internal",
            "encoder_weights": "none",
        },
        "num_classes": 6,
    }


def _checkpoint(*, fold: object = 0, explicit: bool = True) -> dict[str, object]:
    effective = _effective_config(fold)
    payload: dict[str, object] = {
        "effective_config": effective,
        "config_sha256": canonical_sha256(effective),
    }
    if explicit:
        payload.update(
            {
                "protocol_version": PROTOCOL_VERSION,
                "heldout_fold": fold,
                "split_id": split_id_for_fold(fold),
            }
        )
    return payload


def test_registry_declares_binding_identities() -> None:
    assert PROTOCOL_VERSION == "puma_protocol_v1"
    assert FOLD_ASSIGNMENT_ID == "puma_seed2026"
    assert FOLD_SEED == 2026
    assert VALID_FOLDS == (0, 1, 2, 3, 4)
    assert SCORE_SCOPES == (
        "fair_cv",
        "official_preliminary",
        "official_final",
        "diagnostic_pretrained",
    )
    assert LOCAL_EVALUATOR_ALLOWED_SCOPES == (
        "fair_cv",
        "diagnostic_pretrained",
    )
    assert AGGREGATION_IDENTITIES == (
        "official_per_roi",
        "aggregate_counts",
        "tissue_micro",
    )
    assert NUCLEI_CENTROID_MATCHING_RADIUS_PIXELS == 15.0


@pytest.mark.parametrize("fold", VALID_FOLDS)
def test_validate_fold_and_split_accept_every_valid_fold(fold: int) -> None:
    assert validate_fold(fold) == fold
    assert split_id_for_fold(fold) == f"puma_seed2026_fold{fold}"


@pytest.mark.parametrize("fold", [True, False, 0.0, 1.5, "0", None, -1, 5])
def test_validate_fold_rejects_malformed_types_and_ranges(fold: object) -> None:
    with pytest.raises(ProtocolError, match="fold"):
        validate_fold(fold)


def test_registry_evaluator_specs_bind_existing_class_orders() -> None:
    tissue = get_evaluator_spec("tissue")
    track1 = get_evaluator_spec("nuclei", track=1)
    track2 = get_evaluator_spec("nuclei", track=2)

    assert tissue.aggregation_method is AggregationMethod.TISSUE_MICRO
    assert "931247b7afb85fb951ec8c9bab2b9ec97590a1d3" in tissue.evaluator_revision
    assert "ac4a69ce327f8f0d36e487ca0990ce9756671592" in tissue.evaluator_revision
    assert tissue.source_sha256 in tissue.evaluator_revision
    assert tissue.metric_schema_version == "puma_tissue_micro_pinned_v2"
    assert tissue.label_schema_version == "puma_tissue_labels_v1"
    assert tissue.class_order == tuple(TISSUE_ID_TO_NAME.values())
    assert track1.class_order == tuple(TRACK1_NUCLEI)
    assert track2.class_order == tuple(TRACK2_NUCLEI)
    assert track1.distance_threshold == track2.distance_threshold == 15.0
    assert track1.upstream_commit in track1.evaluator_revision
    assert track1.source_sha256 in track1.evaluator_revision
    assert track2.upstream_commit in track2.evaluator_revision
    assert track2.source_sha256 in track2.evaluator_revision


def test_track1_nuclei_composite_producer_is_registered_for_strict_oof() -> None:
    producer = get_oof_producer_spec("nuclei", track=1)
    assert producer.supported
    assert producer.producer_schema_version == "puma_nuclei_composite_checkpoint_v1"
    assert producer.prediction_schema_version == "puma_nuclei_prediction_v1"


def test_track2_nuclei_producer_remains_fail_closed_until_implemented() -> None:
    producer = get_oof_producer_spec("nuclei", track=2)
    assert not producer.supported


@pytest.mark.parametrize(
    ("task", "track"), [("unknown", None), ("tissue", 1), ("nuclei", None), ("nuclei", 3)]
)
def test_evaluator_lookup_rejects_unknown_task_or_track(
    task: str, track: int | None
) -> None:
    with pytest.raises(ProtocolError):
        get_evaluator_spec(task, track=track)


@pytest.mark.parametrize("scope", [ScoreScope.FAIR_CV, "fair_cv", "diagnostic_pretrained"])
def test_local_scope_accepts_exact_local_contract(scope: object) -> None:
    assert validate_local_scope(scope).value in LOCAL_EVALUATOR_ALLOWED_SCOPES


@pytest.mark.parametrize(
    "scope", ["official_preliminary", "official_final", "unknown", 1, None]
)
def test_local_scope_rejects_official_and_unknown_contracts(scope: object) -> None:
    with pytest.raises(ProtocolError, match="local evaluator"):
        validate_local_scope(scope)


@pytest.mark.parametrize("value", [15.0, 15, 15.0])
def test_nuclei_radius_accepts_only_the_fixed_numeric_value(value: object) -> None:
    assert validate_nuclei_distance_threshold(value) == 15.0


@pytest.mark.parametrize(
    "value", [True, 14.999, 15.001, float("nan"), float("inf"), -float("inf"), "15.0"]
)
def test_nuclei_radius_rejects_altered_nonfinite_and_wrong_types(value: object) -> None:
    with pytest.raises(ProtocolError, match="distance"):
        validate_nuclei_distance_threshold(value)


def test_new_checkpoint_explicit_fold_binding_resolves() -> None:
    assert resolve_trusted_heldout_fold(_checkpoint()) == 0


def test_historical_checkpoint_hash_bound_effective_fold_resolves() -> None:
    assert resolve_trusted_heldout_fold(_checkpoint(explicit=False)) == 0


@pytest.mark.parametrize(
    "mutation",
    [
        "effective_conflict",
        "split_conflict",
        "malformed_explicit_fold",
        "tampered_hash",
        "partial_explicit_binding",
        "protocol_conflict",
    ],
)
def test_checkpoint_fold_binding_fails_closed(mutation: str) -> None:
    checkpoint = _checkpoint()
    if mutation == "effective_conflict":
        checkpoint["effective_config"] = _effective_config(1)
        checkpoint["config_sha256"] = canonical_sha256(checkpoint["effective_config"])
    elif mutation == "split_conflict":
        checkpoint["split_id"] = "puma_seed2026_fold1"
    elif mutation == "malformed_explicit_fold":
        checkpoint["heldout_fold"] = True
    elif mutation == "tampered_hash":
        checkpoint["config_sha256"] = "0" * 64
    elif mutation == "partial_explicit_binding":
        del checkpoint["split_id"]
    elif mutation == "protocol_conflict":
        checkpoint["protocol_version"] = "other_protocol"

    with pytest.raises(ProtocolError):
        resolve_trusted_heldout_fold(checkpoint)


def test_historical_checkpoint_malformed_effective_fold_fails_closed() -> None:
    checkpoint = _checkpoint(fold="0", explicit=False)
    with pytest.raises(ProtocolError, match="effective_config.cli.fold"):
        resolve_trusted_heldout_fold(checkpoint)


def test_provenance_v2_compatibility_alias_is_registry_derived() -> None:
    from puma_research.provenance_v2 import (
        SUPPORTED_PROTOCOL_IDENTITIES as PROVENANCE_SUPPORTED_IDENTITIES,
    )

    assert PROVENANCE_SUPPORTED_IDENTITIES is SUPPORTED_PROTOCOL_IDENTITIES


def test_checkpoint_fixture_helper_does_not_share_mutable_state() -> None:
    first = _checkpoint()
    second = deepcopy(first)
    assert first == second
    assert first is not second
