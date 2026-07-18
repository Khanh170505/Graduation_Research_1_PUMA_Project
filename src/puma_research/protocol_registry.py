"""Canonical PUMA protocol, fold, scope, and evaluator identities."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Mapping

from puma_research.labels import TISSUE_ID_TO_NAME, TRACK1_NUCLEI, TRACK2_NUCLEI
from puma_research.provenance import canonical_sha256


class ProtocolError(ValueError):
    """Raised when a protocol-bound identity fails closed validation."""


class ScoreScope(str, Enum):
    FAIR_CV = "fair_cv"
    OFFICIAL_PRELIMINARY = "official_preliminary"
    OFFICIAL_FINAL = "official_final"
    DIAGNOSTIC_PRETRAINED = "diagnostic_pretrained"


class AggregationMethod(str, Enum):
    OFFICIAL_PER_ROI = "official_per_roi"
    AGGREGATE_COUNTS = "aggregate_counts"
    TISSUE_MICRO = "tissue_micro"


PROTOCOL_VERSION = "puma_protocol_v1"
FOLD_ASSIGNMENT_ID = "puma_seed2026"
FOLD_SEED = 2026
VALID_FOLDS = (0, 1, 2, 3, 4)
SPLIT_ID_TEMPLATE = "puma_seed2026_fold{fold}"

SCORE_SCOPES = tuple(item.value for item in ScoreScope)
LOCAL_EVALUATOR_ALLOWED_SCOPES = (
    ScoreScope.FAIR_CV.value,
    ScoreScope.DIAGNOSTIC_PRETRAINED.value,
)
AGGREGATION_IDENTITIES = tuple(item.value for item in AggregationMethod)

NUCLEI_CENTROID_MATCHING_RADIUS_PIXELS = 15.0

TISSUE_SOURCE_SHA256 = (
    "212ffb8b0920a11d6b8282dc65ae2b3d629452d8d92f2a91ddb88c92232997c2"
)
TRACK1_UPSTREAM_COMMIT = "931247b7afb85fb951ec8c9bab2b9ec97590a1d3"
TRACK2_UPSTREAM_COMMIT = "ac4a69ce327f8f0d36e487ca0990ce9756671592"
TRACK1_NUCLEI_SOURCE_SHA256 = (
    "2f6b280cd5d65f8ec8049327275069c62b7ebd2bd3147d92d9575cfb535f5d92"
)
TRACK2_NUCLEI_SOURCE_SHA256 = (
    "cf71d3bc8c035e4d29c7a091f9528021d7382c107008fc269bc3e405df308db7"
)
TRACK1_REPOSITORY_URL = "https://github.com/tueimage/PUMA-challenge-eval-track1.git"
TRACK2_REPOSITORY_URL = "https://github.com/tueimage/PUMA-challenge-eval-track2.git"

TISSUE_EVALUATOR_REVISION = (
    "puma_protocol_v1:tissue_official_adapter_v2:"
    f"track1@{TRACK1_UPSTREAM_COMMIT}:track2@{TRACK2_UPSTREAM_COMMIT}:"
    f"source@{TISSUE_SOURCE_SHA256}"
)
TISSUE_METRIC_SCHEMA_VERSION = "puma_tissue_micro_pinned_v2"
TISSUE_LABEL_SCHEMA_VERSION = "puma_tissue_labels_v1"

NUCLEI_TRACK1_EVALUATOR_REVISION = (
    "puma_protocol_v1:nuclei_track1_official_adapter_v2:"
    f"commit@{TRACK1_UPSTREAM_COMMIT}:source@{TRACK1_NUCLEI_SOURCE_SHA256}"
)
NUCLEI_TRACK1_METRIC_SCHEMA_VERSION = "puma_nuclei_track1_official_pinned_v2"
NUCLEI_TRACK1_LABEL_SCHEMA_VERSION = "puma_nuclei_track1_labels_v1"

NUCLEI_TRACK2_EVALUATOR_REVISION = (
    "puma_protocol_v1:nuclei_track2_official_adapter_v2:"
    f"commit@{TRACK2_UPSTREAM_COMMIT}:source@{TRACK2_NUCLEI_SOURCE_SHA256}"
)
NUCLEI_TRACK2_METRIC_SCHEMA_VERSION = "puma_nuclei_track2_official_pinned_v2"
NUCLEI_TRACK2_LABEL_SCHEMA_VERSION = "puma_nuclei_track2_labels_v1"


@dataclass(frozen=True)
class EvaluatorSpec:
    task: str
    track: int | None
    aggregation_method: AggregationMethod
    evaluator_revision: str
    metric_schema_version: str
    label_schema_version: str
    class_order: tuple[str, ...]
    distance_threshold: float | None = None
    repository_url: str | None = None
    upstream_commit: str | None = None
    source_sha256: str | None = None


@dataclass(frozen=True)
class OOFProducerSpec:
    task: str
    track: int | None
    producer_schema_version: str
    prediction_schema_version: str
    prediction_content_type: str
    registered_folds: tuple[int, ...]
    validator_key: str
    supported: bool


@dataclass(frozen=True)
class EvaluationIdentity:
    score_scope: ScoreScope
    aggregation_method: AggregationMethod
    split_id: str
    base_prediction_id: str

    def validate(self) -> None:
        if not isinstance(self.score_scope, ScoreScope):
            raise ProtocolError("score_scope must be a ScoreScope")
        if not isinstance(self.aggregation_method, AggregationMethod):
            raise ProtocolError("aggregation_method must be an AggregationMethod")
        if not isinstance(self.split_id, str) or not self.split_id.strip():
            raise ProtocolError("split_id must be non-empty")
        if (
            not isinstance(self.base_prediction_id, str)
            or not self.base_prediction_id.strip()
        ):
            raise ProtocolError("base_prediction_id must be non-empty")


_EVALUATOR_SPECS: dict[tuple[str, int | None], EvaluatorSpec] = {
    ("tissue", None): EvaluatorSpec(
        task="tissue",
        track=None,
        aggregation_method=AggregationMethod.TISSUE_MICRO,
        evaluator_revision=TISSUE_EVALUATOR_REVISION,
        metric_schema_version=TISSUE_METRIC_SCHEMA_VERSION,
        label_schema_version=TISSUE_LABEL_SCHEMA_VERSION,
        class_order=tuple(TISSUE_ID_TO_NAME.values()),
        repository_url=f"{TRACK1_REPOSITORY_URL};{TRACK2_REPOSITORY_URL}",
        upstream_commit=f"{TRACK1_UPSTREAM_COMMIT};{TRACK2_UPSTREAM_COMMIT}",
        source_sha256=TISSUE_SOURCE_SHA256,
    ),
    ("nuclei", 1): EvaluatorSpec(
        task="nuclei",
        track=1,
        aggregation_method=AggregationMethod.OFFICIAL_PER_ROI,
        evaluator_revision=NUCLEI_TRACK1_EVALUATOR_REVISION,
        metric_schema_version=NUCLEI_TRACK1_METRIC_SCHEMA_VERSION,
        label_schema_version=NUCLEI_TRACK1_LABEL_SCHEMA_VERSION,
        class_order=tuple(TRACK1_NUCLEI),
        distance_threshold=NUCLEI_CENTROID_MATCHING_RADIUS_PIXELS,
        repository_url=TRACK1_REPOSITORY_URL,
        upstream_commit=TRACK1_UPSTREAM_COMMIT,
        source_sha256=TRACK1_NUCLEI_SOURCE_SHA256,
    ),
    ("nuclei", 2): EvaluatorSpec(
        task="nuclei",
        track=2,
        aggregation_method=AggregationMethod.OFFICIAL_PER_ROI,
        evaluator_revision=NUCLEI_TRACK2_EVALUATOR_REVISION,
        metric_schema_version=NUCLEI_TRACK2_METRIC_SCHEMA_VERSION,
        label_schema_version=NUCLEI_TRACK2_LABEL_SCHEMA_VERSION,
        class_order=tuple(TRACK2_NUCLEI),
        distance_threshold=NUCLEI_CENTROID_MATCHING_RADIUS_PIXELS,
        repository_url=TRACK2_REPOSITORY_URL,
        upstream_commit=TRACK2_UPSTREAM_COMMIT,
        source_sha256=TRACK2_NUCLEI_SOURCE_SHA256,
    ),
}

_OOF_PRODUCER_SPECS: dict[tuple[str, int | None], OOFProducerSpec] = {
    ("tissue", None): OOFProducerSpec(
        task="tissue",
        track=None,
        producer_schema_version="puma_tissue_checkpoint_v2",
        prediction_schema_version="puma_tissue_prediction_v1",
        prediction_content_type="tissue_mask_directory",
        registered_folds=VALID_FOLDS,
        validator_key="tissue_checkpoint_prediction_v1",
        supported=True,
    ),
    ("nuclei", 1): OOFProducerSpec(
        task="nuclei",
        track=1,
        producer_schema_version="puma_nuclei_composite_checkpoint_v1",
        prediction_schema_version="puma_nuclei_prediction_v1",
        prediction_content_type="nuclei_multiple_polygons_directory",
        registered_folds=VALID_FOLDS,
        validator_key="nuclei_composite_checkpoint_prediction_v1",
        supported=True,
    ),
    ("nuclei", 2): OOFProducerSpec(
        task="nuclei",
        track=2,
        producer_schema_version="puma_nuclei_checkpoint_unregistered",
        prediction_schema_version="puma_nuclei_prediction_v1",
        prediction_content_type="nuclei_multiple_polygons_directory",
        registered_folds=VALID_FOLDS,
        validator_key="nuclei_unavailable",
        supported=False,
    ),
}


SUPPORTED_PROTOCOL_IDENTITIES = {
    PROTOCOL_VERSION: {
        "aggregation_method": AggregationMethod.TISSUE_MICRO.value,
        "evaluator_revision": TISSUE_EVALUATOR_REVISION,
        "metric_schema_version": TISSUE_METRIC_SCHEMA_VERSION,
        "label_schema_version": TISSUE_LABEL_SCHEMA_VERSION,
        "split_id_template": SPLIT_ID_TEMPLATE,
    }
}


def validate_fold(value: object, field_name: str = "fold") -> int:
    """Return a valid fold only for a plain ``int`` in the registry range."""

    if type(value) is not int:
        raise ProtocolError(f"{field_name} must be a plain integer fold ID")
    if value not in VALID_FOLDS:
        raise ProtocolError(
            f"{field_name} must be one of {VALID_FOLDS}, received {value}"
        )
    return value


def split_id_for_fold(fold: object) -> str:
    return SPLIT_ID_TEMPLATE.format(fold=validate_fold(fold))


def validate_local_scope(value: object) -> ScoreScope:
    try:
        scope = value if isinstance(value, ScoreScope) else ScoreScope(value)
    except (TypeError, ValueError) as exc:
        raise ProtocolError(f"local evaluator received unknown score_scope {value!r}") from exc
    if scope.value not in LOCAL_EVALUATOR_ALLOWED_SCOPES:
        raise ProtocolError(
            "local evaluator rejects official challenge score_scope "
            f"{scope.value!r}"
        )
    return scope


def get_evaluator_spec(task: object, *, track: object = None) -> EvaluatorSpec:
    if not isinstance(task, str):
        raise ProtocolError("evaluator task must be 'tissue' or 'nuclei'")
    if task == "tissue":
        if track is not None:
            raise ProtocolError("tissue evaluator does not accept a nuclei track")
        return _EVALUATOR_SPECS[("tissue", None)]
    if task != "nuclei":
        raise ProtocolError(f"unknown evaluator task {task!r}")
    if type(track) is not int or track not in (1, 2):
        raise ProtocolError("nuclei evaluator track must be plain integer 1 or 2")
    return _EVALUATOR_SPECS[("nuclei", track)]


def validate_nuclei_distance_threshold(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProtocolError("nuclei distance threshold must be finite numeric 15.0")
    normalized = float(value)
    if (
        not math.isfinite(normalized)
        or normalized != NUCLEI_CENTROID_MATCHING_RADIUS_PIXELS
    ):
        raise ProtocolError(
            "nuclei distance threshold must be exactly finite numeric 15.0 pixels"
        )
    return NUCLEI_CENTROID_MATCHING_RADIUS_PIXELS


def resolve_trusted_heldout_fold(checkpoint: object) -> int:
    """Resolve a checkpoint fold from hash-bound effective configuration.

    Historical checkpoints may omit all top-level binding fields. Once any new
    top-level binding field is present, the complete explicit binding is
    required and must agree with the effective configuration.
    """

    if not isinstance(checkpoint, Mapping):
        raise ProtocolError("checkpoint payload must be a mapping")
    effective_config = checkpoint.get("effective_config")
    if not isinstance(effective_config, Mapping):
        raise ProtocolError("checkpoint is missing effective_config")
    config_sha256 = checkpoint.get("config_sha256")
    if not isinstance(config_sha256, str) or not config_sha256:
        raise ProtocolError("checkpoint config_sha256 must be a non-empty string")
    try:
        observed_hash = canonical_sha256(dict(effective_config))
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ProtocolError("checkpoint effective_config is not canonical JSON") from exc
    if config_sha256 != observed_hash:
        raise ProtocolError("checkpoint config_sha256 conflicts with effective_config")

    cli = effective_config.get("cli")
    if not isinstance(cli, Mapping):
        raise ProtocolError("checkpoint effective_config is missing cli")
    effective_fold = validate_fold(
        cli.get("fold"), "checkpoint effective_config.cli.fold"
    )

    explicit_fields = ("protocol_version", "heldout_fold", "split_id")
    present = [field in checkpoint for field in explicit_fields]
    if not any(present):
        return effective_fold
    if not all(present):
        raise ProtocolError(
            "checkpoint explicit fold binding requires protocol_version, "
            "heldout_fold, and split_id"
        )
    if checkpoint.get("protocol_version") != PROTOCOL_VERSION:
        raise ProtocolError("checkpoint protocol_version conflicts with registry")
    heldout_fold = validate_fold(
        checkpoint.get("heldout_fold"), "checkpoint heldout_fold"
    )
    if heldout_fold != effective_fold:
        raise ProtocolError(
            "checkpoint heldout_fold conflicts with effective_config.cli.fold"
        )
    expected_split = split_id_for_fold(heldout_fold)
    if checkpoint.get("split_id") != expected_split:
        raise ProtocolError("checkpoint split_id conflicts with heldout_fold")
    return heldout_fold


def registry_evaluator_specs() -> tuple[EvaluatorSpec, ...]:
    return tuple(_EVALUATOR_SPECS[key] for key in (("tissue", None), ("nuclei", 1), ("nuclei", 2)))


def get_oof_producer_spec(task: object, *, track: object = None) -> OOFProducerSpec:
    if task == "tissue" and track is None:
        return _OOF_PRODUCER_SPECS[("tissue", None)]
    if task == "nuclei" and type(track) is int and track in (1, 2):
        return _OOF_PRODUCER_SPECS[("nuclei", track)]
    raise ProtocolError("unsupported OOF producer task/track")


def registry_oof_producer_specs() -> tuple[OOFProducerSpec, ...]:
    return tuple(
        _OOF_PRODUCER_SPECS[key]
        for key in (("tissue", None), ("nuclei", 1), ("nuclei", 2))
    )
