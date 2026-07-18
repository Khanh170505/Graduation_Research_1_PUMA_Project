from __future__ import annotations

import importlib
import json
import shutil
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_NUCLEI_CASES = {
    "perfect_single_class_match",
    "configured_class_absent_in_one_roi",
    "strict_radius_boundary",
    "higher_confidence_farther_wins",
    "equal_confidence_smaller_distance",
    "stable_complete_tie",
    "duplicate_predictions",
    "duplicate_centroids_unequal_scores",
    "empty_predictions",
    "empty_ground_truth",
    "all_empty_raw",
    "wrong_class_nearby",
    "multi_roi_aggregation_divergence",
    "roi_order_permutation",
}
EXPECTED_TISSUE_CASES = {
    "perfect_masks",
    "wrong_class",
    "one_sided_absence",
    "both_sided_absence",
    "all_five_foreground_classes",
    "micro_aggregation_order",
}


def _adapter():
    return importlib.import_module("puma_research.official_evaluator_adapter")


def test_vendor_manifest_verifies_all_pinned_files_and_revisions() -> None:
    adapter = _adapter()
    evidence = adapter.verify_vendor_manifest(ROOT)

    assert evidence["passed"] is True
    assert evidence["tracked_file_count"] == 8
    assert evidence["tracks"]["1"]["commit"] == (
        "931247b7afb85fb951ec8c9bab2b9ec97590a1d3"
    )
    assert evidence["tracks"]["2"]["commit"] == (
        "ac4a69ce327f8f0d36e487ca0990ce9756671592"
    )
    assert evidence["tracks"]["1"]["files"]["eval_nuclei.py"] == (
        "2f6b280cd5d65f8ec8049327275069c62b7ebd2bd3147d92d9575cfb535f5d92"
    )
    assert evidence["tracks"]["2"]["files"]["eval_nuclei.py"] == (
        "cf71d3bc8c035e4d29c7a091f9528021d7382c107008fc269bc3e405df308db7"
    )


def test_vendor_verifier_fails_closed_on_hash_missing_extra_and_commit(
    tmp_path: Path,
) -> None:
    adapter = _adapter()
    copied_root = tmp_path / "workspace"
    copied_vendor = copied_root / "vendor" / "puma_challenge_evaluator"
    shutil.copytree(ROOT / "vendor" / "puma_challenge_evaluator", copied_vendor)

    target = copied_vendor / "track1" / "eval_nuclei.py"
    target.write_bytes(target.read_bytes() + b"\n")
    with pytest.raises(adapter.VendorVerificationError, match="hash mismatch"):
        adapter.verify_vendor_manifest(copied_root)

    shutil.rmtree(copied_vendor)
    shutil.copytree(ROOT / "vendor" / "puma_challenge_evaluator", copied_vendor)
    (copied_vendor / "track2" / "LICENSE").unlink()
    with pytest.raises(adapter.VendorVerificationError, match="missing"):
        adapter.verify_vendor_manifest(copied_root)

    shutil.rmtree(copied_vendor)
    shutil.copytree(ROOT / "vendor" / "puma_challenge_evaluator", copied_vendor)
    (copied_vendor / "track2" / "unexpected.txt").write_text("x", encoding="utf-8")
    with pytest.raises(adapter.VendorVerificationError, match="extra"):
        adapter.verify_vendor_manifest(copied_root)

    shutil.rmtree(copied_vendor)
    shutil.copytree(ROOT / "vendor" / "puma_challenge_evaluator", copied_vendor)
    manifest_path = copied_vendor / "upstream_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["tracks"][0]["commit"] = "0" * 40
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(adapter.VendorVerificationError, match="commit mismatch"):
        adapter.verify_vendor_manifest(copied_root)


@pytest.mark.parametrize("track", [1, 2])
def test_nuclei_fixture_executes_full_case_matrix_with_exact_parity(track: int) -> None:
    adapter = _adapter()
    fixture = adapter.build_official_parity_fixture(tracks=(track,))
    track_result = fixture["tracks"][str(track)]

    assert set(track_result["nuclei_cases"]) == EXPECTED_NUCLEI_CASES
    for case in track_result["nuclei_cases"].values():
        assert case["parity"] is True
        assert case["tolerance"] == 1e-12
    boundary = track_result["nuclei_cases"]["strict_radius_boundary"]
    assert boundary["normalized_results"]["aggregate_counts"]["micro"] == {
        "precision": 0.5,
        "recall": 0.5,
        "f1": 0.5,
    }
    duplicate = track_result["nuclei_cases"][
        "duplicate_centroids_unequal_scores"
    ]
    assert duplicate["match_trace"]["selected_prediction_indices"] == [1]
    assert duplicate["match_trace"]["consumed_prediction_indices"] == [0]
    all_empty = track_result["nuclei_cases"]["all_empty_raw"]
    assert all_empty["exact_raw_special_values"] == {"macro.f1_score": "NaN"}
    assert all_empty["normalized_results"]["project_normalized"]["macro"]["f1"] == 0.0


def test_aggregation_names_diverge_and_are_roi_order_invariant() -> None:
    adapter = _adapter()
    fixture = adapter.build_official_parity_fixture(tracks=(1,))
    cases = fixture["tracks"]["1"]["nuclei_cases"]
    divergent = cases["multi_roi_aggregation_divergence"]["normalized_results"]

    assert divergent["official_per_roi"]["f1_per_class"]["nuclei_tumor"] == 0.5
    assert divergent["aggregate_counts"]["nuclei_tumor"]["f1"] == pytest.approx(
        2.0 / 11.0, abs=1e-12
    )
    assert cases["roi_order_permutation"]["permutation_invariant"] is True
    assert cases["roi_order_permutation"]["sample_ids_preserved"] is True


@pytest.mark.parametrize("track", [1, 2])
def test_tissue_fixture_executes_required_pinned_cases(track: int) -> None:
    adapter = _adapter()
    fixture = adapter.build_official_parity_fixture(tracks=(track,))
    cases = fixture["tracks"][str(track)]["tissue_cases"]

    assert set(cases) == EXPECTED_TISSUE_CASES
    assert all(case["parity"] is True for case in cases.values())
    assert all(case["official_epsilon"] == 0.00001 for case in cases.values())
    assert cases["both_sided_absence"]["per_roi"]["tissue_stroma"] == 1.0
    assert cases["both_sided_absence"]["micro"]["tissue_stroma"] == 0.0
    assert cases["micro_aggregation_order"]["roi_order_invariant"] is True


def test_canonical_fixture_is_hash_bound_and_detects_mutation(tmp_path: Path) -> None:
    adapter = _adapter()
    canonical = ROOT / "tests" / "fixtures" / "official_evaluator_parity.json"
    loaded = adapter.load_and_verify_parity_fixture(canonical, ROOT)

    assert loaded["schema_version"] == "puma_official_evaluator_parity_v1"
    assert loaded["fixture_fingerprint"] == adapter.parity_fixture_fingerprint(loaded)
    assert loaded == adapter.build_official_parity_fixture()

    mutated_path = tmp_path / "mutated.json"
    mutated = json.loads(canonical.read_text(encoding="utf-8"))
    mutated["tracks"]["1"]["nuclei_cases"]["perfect_single_class_match"][
        "parity"
    ] = False
    mutated_path.write_text(json.dumps(mutated), encoding="utf-8")
    with pytest.raises(adapter.ParityFixtureError, match="fingerprint"):
        adapter.load_and_verify_parity_fixture(mutated_path, ROOT)

