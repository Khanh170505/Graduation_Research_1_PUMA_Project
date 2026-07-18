from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class TissueGateDecision:
    passed: bool
    micro_before: float
    micro_after: float
    micro_gain: float
    rare_mean_before: float
    rare_mean_after: float
    minimum_gain: float
    present_rare_classes: tuple[str, ...]
    absent_rare_classes: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _validated_rare_support(
    baseline: dict,
    candidate: dict,
    rare_classes: list[str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    present: list[str] = []
    absent: list[str] = []
    for name in rare_classes:
        baseline_class = baseline["per_class"][name]
        candidate_class = candidate["per_class"][name]
        baseline_support = (
            baseline_class["gt_pixels"],
            baseline_class["present_in_ground_truth"],
        )
        candidate_support = (
            candidate_class["gt_pixels"],
            candidate_class["present_in_ground_truth"],
        )
        if baseline_support != candidate_support:
            raise ValueError(
                f"support mismatch for rare class {name}: "
                f"baseline={baseline_support}, candidate={candidate_support}"
            )
        if bool(baseline_class["present_in_ground_truth"]):
            present.append(name)
        else:
            absent.append(name)

    if not present:
        raise ValueError("no configured rare class is present in ground truth")
    return tuple(present), tuple(absent)


def _rare_mean(report: dict, present_rare_classes: tuple[str, ...]) -> float:
    values = [
        float(report["per_class"][name]["dice"])
        for name in present_rare_classes
    ]
    return float(sum(values) / len(values))


def evaluate_tissue_gate(
    baseline: dict,
    candidate: dict,
    rare_classes: list[str],
    minimum_gain: float = 0.03,
) -> TissueGateDecision:
    before = float(baseline["average_micro_dice"])
    after = float(candidate["average_micro_dice"])
    present_rare_classes, absent_rare_classes = _validated_rare_support(
        baseline,
        candidate,
        rare_classes,
    )
    rare_before = _rare_mean(baseline, present_rare_classes)
    rare_after = _rare_mean(candidate, present_rare_classes)
    gain = after - before
    return TissueGateDecision(
        passed=gain >= minimum_gain and rare_after >= rare_before,
        micro_before=before,
        micro_after=after,
        micro_gain=gain,
        rare_mean_before=rare_before,
        rare_mean_after=rare_after,
        minimum_gain=minimum_gain,
        present_rare_classes=present_rare_classes,
        absent_rare_classes=absent_rare_classes,
    )
