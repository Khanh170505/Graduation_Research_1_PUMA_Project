from __future__ import annotations

from typing import Iterable

from puma_research.protocol_registry import (
    AggregationMethod,
    EvaluationIdentity,
    ProtocolError,
    ScoreScope,
    validate_fold,
)


def validate_oof_exclusion(sample_fold: int, training_folds: Iterable[int]) -> None:
    normalized_sample_fold = validate_fold(sample_fold, "sample_fold")
    normalized: set[int] = set()
    try:
        for index, fold in enumerate(training_folds):
            normalized.add(
                validate_fold(fold, f"training_folds[{index}]")
            )
    except ProtocolError:
        raise
    except (TypeError, ValueError) as exc:
        raise ProtocolError(
            "training_folds must be an iterable of plain integer fold IDs"
        ) from exc

    if normalized_sample_fold in normalized:
        raise ProtocolError(
            f"OOF violation: sample fold {sample_fold} appears in training folds {sorted(normalized)}"
        )
