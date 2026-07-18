"""Revision-pinned adapters for the official PUMA evaluator functions.

The vendored sources are executed byte-for-byte through ``compile``/``exec``.
They are never imported as packages, which avoids writing ``__pycache__`` into
the immutable vendor tree.  Project normalization and diagnostics live here,
outside the vendor directory.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import tempfile
import types
from typing import Any, Iterable, Iterator, Mapping, Sequence
import warnings

import numpy as np
from PIL import Image

from .labels import TISSUE_ID_TO_NAME
from .metrics import nuclei_scores_from_counts
from .path_identity import canonical_path_identity
from .protocol_registry import get_evaluator_spec


VENDOR_MANIFEST_SCHEMA = "puma_official_evaluator_vendor_manifest_v1"
PARITY_FIXTURE_SCHEMA = "puma_official_evaluator_parity_v1"
PARITY_FIXTURE_V2_SCHEMA = "puma_official_evaluator_parity_v2"
PARITY_FIXTURE_V3_SCHEMA = "puma_official_evaluator_parity_v3"
DIAGNOSTIC_SCHEMA = "puma_diagnostic_error_by_tissue_v1"
INPUT_FINGERPRINT_SCHEMA = "puma_nuclei_evaluation_inputs_v1"
MATCHING_RADIUS = 15.0
FLOAT_TOLERANCE = 1e-12
OFFICIAL_TISSUE_EPSILON = 0.00001
LICENSE_SHA256 = "24e46c399bbb182ee62746a11d15fe15cdb8f59ae44fb2b6cacb527c2f023cb3"
NUCLEI_PARITY_CASE_NAMES = frozenset(
    {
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
)
TISSUE_PARITY_CASE_NAMES = frozenset(
    {
        "perfect_masks",
        "wrong_class",
        "one_sided_absence",
        "both_sided_absence",
        "all_five_foreground_classes",
        "micro_aggregation_order",
    }
)

EXPECTED_TRACKS: dict[int, dict[str, Any]] = {
    1: {
        "repository_url": "https://github.com/tueimage/PUMA-challenge-eval-track1.git",
        "commit": "931247b7afb85fb951ec8c9bab2b9ec97590a1d3",
        "commit_timestamp": "2025-01-21T14:47:48+01:00",
        "files": {
            "eval_nuclei.py": "2f6b280cd5d65f8ec8049327275069c62b7ebd2bd3147d92d9575cfb535f5d92",
            "evaluate_tissue.py": "212ffb8b0920a11d6b8282dc65ae2b3d629452d8d92f2a91ddb88c92232997c2",
            "evaluate.py": "b497771798bad0c5e9cf3a924e11ac7b82982ec534932cb750ebe22177f67656",
            "LICENSE": LICENSE_SHA256,
        },
    },
    2: {
        "repository_url": "https://github.com/tueimage/PUMA-challenge-eval-track2.git",
        "commit": "ac4a69ce327f8f0d36e487ca0990ce9756671592",
        "commit_timestamp": "2025-01-21T14:48:27+01:00",
        "files": {
            "eval_nuclei.py": "cf71d3bc8c035e4d29c7a091f9528021d7382c107008fc269bc3e405df308db7",
            "evaluate_tissue.py": "212ffb8b0920a11d6b8282dc65ae2b3d629452d8d92f2a91ddb88c92232997c2",
            "evaluate.py": "a1e77290523bb4f12b359334eadefcb56886816f316c644082d624cfb6940053",
            "LICENSE": LICENSE_SHA256,
        },
    },
}


class VendorVerificationError(RuntimeError):
    """The pinned vendor manifest or one of its files is invalid."""


class ParityFixtureError(RuntimeError):
    """The persisted parity fixture is missing, malformed, or mutated."""


class DiagnosticReconstructionError(RuntimeError):
    """An error-by-tissue diagnostic cannot reconstruct official counts."""


@dataclass(frozen=True)
class VerifiedReferenceCoverage(Mapping[str, Any]):
    """Opaque proof that fixture-v3 coverage was validated for one root/track."""

    fixture_schema_version: str
    fixture_fingerprint: str
    track: int
    evaluator_revision: str
    upstream_commit: str | None
    source_sha256: str | None
    _root_identity: str
    _vendor_fingerprint: str

    _PUBLIC_FIELDS = (
        "fixture_schema_version",
        "fixture_fingerprint",
        "track",
        "evaluator_revision",
        "upstream_commit",
        "source_sha256",
    )

    def __getitem__(self, key: str) -> Any:
        if key not in self._PUBLIC_FIELDS:
            raise KeyError(key)
        return getattr(self, key)

    def __iter__(self) -> Iterator[str]:
        return iter(self._PUBLIC_FIELDS)

    def __len__(self) -> int:
        return len(self._PUBLIC_FIELDS)


_VENDOR_ROOT_CACHE: dict[str, tuple[tuple[tuple[str, int, int], ...], dict[str, Any]]] = {}
_VENDOR_MODULE_CACHE: dict[tuple[str, str, int, str], types.ModuleType] = {}
_VENDOR_SOURCE_CACHE: dict[tuple[str, str, int, str], bytes] = {}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _input_fingerprints(
    ground_truth_payload: Mapping[str, Any],
    prediction_payload: Mapping[str, Any],
) -> dict[str, str]:
    """Bind a reusable evaluation to its exact canonical JSON inputs."""

    return {
        "schema_version": INPUT_FINGERPRINT_SCHEMA,
        "canonicalization": "sorted_compact_json_sha256",
        "ground_truth_sha256": _sha256_bytes(_canonical_bytes(ground_truth_payload)),
        "prediction_sha256": _sha256_bytes(_canonical_bytes(prediction_payload)),
    }


def _manifest_path(root: str | Path) -> Path:
    return Path(root) / "vendor" / "puma_challenge_evaluator" / "upstream_manifest.json"


def verify_vendor_manifest(root: str | Path) -> dict[str, Any]:
    """Verify the offline manifest and exact vendor inventory, failing closed."""

    root_path = Path(root).resolve()
    manifest_path = _manifest_path(root_path)
    if not manifest_path.is_file():
        raise VendorVerificationError(f"missing vendor manifest: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise VendorVerificationError(f"malformed vendor manifest: {exc}") from exc
    if not isinstance(manifest, dict):
        raise VendorVerificationError("malformed vendor manifest: expected object")
    if manifest.get("schema_version") != VENDOR_MANIFEST_SCHEMA:
        raise VendorVerificationError("malformed vendor manifest schema")
    if manifest.get("retrieval_date") != "2026-07-16":
        raise VendorVerificationError("malformed vendor retrieval date")
    if manifest.get("license_sha256") != LICENSE_SHA256:
        raise VendorVerificationError("license hash mismatch in manifest")
    tracks = manifest.get("tracks")
    if not isinstance(tracks, list) or len(tracks) != 2:
        raise VendorVerificationError("malformed vendor tracks")

    expected_paths: set[Path] = set()
    evidence_tracks: dict[str, Any] = {}
    seen_tracks: set[int] = set()
    for entry in tracks:
        if not isinstance(entry, dict) or type(entry.get("track")) is not int:
            raise VendorVerificationError("malformed vendor track entry")
        track = entry["track"]
        if track not in EXPECTED_TRACKS or track in seen_tracks:
            raise VendorVerificationError(f"malformed or duplicate track {track!r}")
        seen_tracks.add(track)
        expected = EXPECTED_TRACKS[track]
        for field in ("repository_url", "commit", "commit_timestamp"):
            if entry.get(field) != expected[field]:
                raise VendorVerificationError(f"{field.replace('_', ' ')} mismatch for track {track}")
        files = entry.get("files")
        if not isinstance(files, list) or len(files) != 4:
            raise VendorVerificationError(f"malformed file list for track {track}")
        observed_files: dict[str, str] = {}
        for file_entry in files:
            if not isinstance(file_entry, dict):
                raise VendorVerificationError(f"malformed file entry for track {track}")
            upstream = file_entry.get("upstream_relative_path")
            digest = file_entry.get("sha256")
            local = file_entry.get("local_vendored_relative_path")
            if upstream not in expected["files"] or upstream in observed_files:
                raise VendorVerificationError(f"malformed tracked file for track {track}")
            if digest != expected["files"][upstream]:
                raise VendorVerificationError(f"manifest hash mismatch for track {track}/{upstream}")
            expected_local = f"vendor/puma_challenge_evaluator/track{track}/{upstream}"
            if local != expected_local:
                raise VendorVerificationError(f"local path mismatch for track {track}/{upstream}")
            local_path = root_path / Path(expected_local)
            expected_paths.add(local_path.resolve())
            if not local_path.is_file():
                raise VendorVerificationError(f"missing tracked vendor file: {expected_local}")
            observed = _sha256_bytes(local_path.read_bytes())
            if observed != digest:
                raise VendorVerificationError(f"hash mismatch for {expected_local}")
            observed_files[str(upstream)] = observed
        evidence_tracks[str(track)] = {
            "repository_url": entry["repository_url"],
            "commit": entry["commit"],
            "commit_timestamp": entry["commit_timestamp"],
            "files": observed_files,
        }

    vendor_root = manifest_path.parent
    actual_paths = {
        path.resolve()
        for path in vendor_root.rglob("*")
        if path.is_file() and path.resolve() != manifest_path.resolve()
    }
    missing = sorted(str(path) for path in expected_paths - actual_paths)
    extra = sorted(str(path) for path in actual_paths - expected_paths)
    if missing:
        raise VendorVerificationError(f"missing tracked vendor files: {missing}")
    if extra:
        raise VendorVerificationError(f"extra tracked vendor files: {extra}")
    return {
        "passed": True,
        "manifest_path": manifest_path.relative_to(root_path).as_posix(),
        "manifest_fingerprint": _sha256_bytes(_canonical_bytes(manifest)),
        "license_sha256": LICENSE_SHA256,
        "tracked_file_count": len(expected_paths),
        "tracks": evidence_tracks,
    }


def _default_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _vendor_state_token(root: Path) -> tuple[tuple[str, int, int], ...]:
    vendor = root / "vendor" / "puma_challenge_evaluator"
    try:
        files = sorted(
            (path for path in vendor.rglob("*") if path.is_file()),
            key=lambda path: path.relative_to(root).as_posix(),
        )
        return tuple(
            (
                path.relative_to(root).as_posix(),
                path.stat().st_size,
                path.stat().st_mtime_ns,
            )
            for path in files
        )
    except OSError as exc:
        raise VendorVerificationError(f"cannot fingerprint vendor root: {exc}") from exc


def _verify_vendor_manifest_cached(root: Path) -> dict[str, Any]:
    root = root.resolve()
    root_identity = canonical_path_identity(root)
    token = _vendor_state_token(root)
    cached = _VENDOR_ROOT_CACHE.get(root_identity)
    if cached is not None and cached[0] == token:
        fingerprint = str(cached[1]["manifest_fingerprint"])
        expected_source_keys = {
            (root_identity, fingerprint, track, filename)
            for track, track_spec in EXPECTED_TRACKS.items()
            for filename in track_spec["files"]
        }
        if expected_source_keys <= _VENDOR_SOURCE_CACHE.keys():
            return cached[1]
    evidence = verify_vendor_manifest(root)
    fingerprint = str(evidence["manifest_fingerprint"])
    verified_sources: dict[tuple[str, str, int, str], bytes] = {}
    for track, track_spec in EXPECTED_TRACKS.items():
        for filename, expected_sha256 in track_spec["files"].items():
            path = (
                root
                / "vendor"
                / "puma_challenge_evaluator"
                / f"track{track}"
                / filename
            )
            source = path.read_bytes()
            if _sha256_bytes(source) != expected_sha256:
                raise VendorVerificationError(
                    f"hash mismatch while caching verified bytes for track {track}/{filename}"
                )
            verified_sources[(root_identity, fingerprint, track, filename)] = source

    for key in [key for key in _VENDOR_SOURCE_CACHE if key[0] == root_identity]:
        del _VENDOR_SOURCE_CACHE[key]
    _VENDOR_SOURCE_CACHE.update(verified_sources)
    _VENDOR_ROOT_CACHE[root_identity] = (token, evidence)
    for key in [key for key in _VENDOR_MODULE_CACHE if key[0] == root_identity]:
        del _VENDOR_MODULE_CACHE[key]
    return evidence


def _load_vendor_module(root: Path, track: int, filename: str) -> types.ModuleType:
    root = root.resolve()
    evidence = _verify_vendor_manifest_cached(root)
    root_identity = canonical_path_identity(root)
    cache_key = (root_identity, str(evidence["manifest_fingerprint"]), track, filename)
    cached = _VENDOR_MODULE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    path = root / "vendor" / "puma_challenge_evaluator" / f"track{track}" / filename
    try:
        source = _VENDOR_SOURCE_CACHE[cache_key]
    except KeyError as exc:
        raise VendorVerificationError(
            f"verified vendor source cache is missing track {track}/{filename}"
        ) from exc
    module = types.ModuleType(f"puma_vendor_track{track}_{path.stem}")
    module.__file__ = str(path)
    exec(compile(source, str(path), "exec"), module.__dict__)
    _VENDOR_MODULE_CACHE[cache_key] = module
    return module


def _features(payload: Mapping[str, Any], filename: str) -> list[dict[str, Any]]:
    polygons = payload.get("polygons", [])
    if not isinstance(polygons, list):
        raise ValueError("Multiple-Polygons payload polygons must be a list")
    result: list[dict[str, Any]] = []
    for polygon in polygons:
        if not isinstance(polygon, Mapping):
            raise ValueError("polygon must be an object")
        points = polygon.get("path_points", [])
        if not isinstance(points, list) or len(points) < 3:
            continue
        coords = np.asarray([[float(point[0]), float(point[1])] for point in points])
        score = float(polygon.get("score", 1.0))
        if not np.all(np.isfinite(coords)) or not math.isfinite(score):
            raise ValueError("polygon coordinates and scores must be finite")
        result.append(
            {
                "filename": filename,
                "category": str(polygon["name"]),
                "centroid": np.mean(coords, axis=0).tolist(),
                "score": score,
            }
        )
    return result


def _pinned_match_trace(
    gt_features: Sequence[Mapping[str, Any]],
    pred_features: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    by_class: dict[str, list[int]] = {}
    for pred_index, pred in enumerate(pred_features):
        by_class.setdefault(str(pred["category"]), []).append(pred_index)
    matches: list[dict[str, Any]] = []
    for gt_index, gt in enumerate(gt_features):
        available = by_class.get(str(gt["category"]), [])
        eligible: list[tuple[int, float, float]] = []
        for pred_index in available:
            pred = pred_features[pred_index]
            distance = float(
                np.linalg.norm(
                    np.asarray(gt["centroid"], dtype=np.float64)
                    - np.asarray(pred["centroid"], dtype=np.float64)
                )
            )
            if distance < MATCHING_RADIUS:
                eligible.append((pred_index, distance, float(pred["score"])))
        eligible.sort(key=lambda item: (-item[2], item[1]))
        if not eligible:
            continue
        selected_index, distance, score = eligible[0]
        selected_centroid = pred_features[selected_index]["centroid"]
        consumed_index: int | None = None
        for position, candidate_index in enumerate(available):
            if np.array_equal(
                pred_features[candidate_index]["centroid"], selected_centroid
            ):
                consumed_index = available.pop(position)
                break
        if consumed_index is None:
            raise RuntimeError("pinned matching removal could not consume prediction")
        matches.append(
            {
                "gt_index": gt_index,
                "selected_prediction_index": selected_index,
                "consumed_prediction_index": consumed_index,
                "distance": distance,
                "score": score,
            }
        )
    return {
        "matches": matches,
        "matched_gt_indices": [item["gt_index"] for item in matches],
        "selected_prediction_indices": [
            item["selected_prediction_index"] for item in matches
        ],
        "consumed_prediction_indices": [
            item["consumed_prediction_index"] for item in matches
        ],
    }


def _canonical_gt_identity(
    feature: Mapping[str, Any], input_index: int
) -> dict[str, Any]:
    return {
        "stable_identity": f"gt:{input_index}",
        "input_index": input_index,
        "class": str(feature["category"]),
        "centroid": [float(value) for value in feature["centroid"]],
    }


def _canonical_prediction_identity(
    feature: Mapping[str, Any], input_index: int
) -> dict[str, Any]:
    return {
        "stable_identity": f"pred:{input_index}",
        "input_index": input_index,
        "class": str(feature["category"]),
        "centroid": [float(value) for value in feature["centroid"]],
        "score": float(feature["score"]),
    }


def _canonical_local_match_trace(
    trace: Mapping[str, Any],
    gt_features: Sequence[Mapping[str, Any]],
    pred_features: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    matches: list[dict[str, Any]] = []
    for match in trace["matches"]:
        gt_index = int(match["gt_index"])
        selected_index = int(match["selected_prediction_index"])
        consumed_index = int(match["consumed_prediction_index"])
        matches.append(
            {
                "gt": _canonical_gt_identity(gt_features[gt_index], gt_index),
                "selected_prediction": _canonical_prediction_identity(
                    pred_features[selected_index], selected_index
                ),
                "distance": float(match["distance"]),
                "consumed_prediction": _canonical_prediction_identity(
                    pred_features[consumed_index], consumed_index
                ),
            }
        )
    return {
        "matches": matches,
        "matched_gt_indices": [int(value) for value in trace["matched_gt_indices"]],
        "selected_prediction_indices": [
            int(value) for value in trace["selected_prediction_indices"]
        ],
        "consumed_prediction_indices": [
            int(value) for value in trace["consumed_prediction_indices"]
        ],
    }


def _canonical_upstream_match_trace(
    module: types.ModuleType,
    gt_features: Sequence[Mapping[str, Any]],
    pred_features: Sequence[Mapping[str, Any]],
    full_matches: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Bind byte-pinned matches to exact stable input occurrences.

    The upstream result exposes the selected ``pred_feature`` object but omits
    the GT object and the duplicate-centroid object consumed internally.  GT
    identity is therefore recovered by running the same byte-pinned function on
    stable GT prefixes.  Selected prediction identity is mapped only with
    Python object identity, never dictionary equality.  Consumption then
    follows the pinned first-equal-centroid deletion rule over exact input
    occurrences.
    """

    pred_index_by_identity = {id(feature): index for index, feature in enumerate(pred_features)}

    def selected_indices(matches: Sequence[Mapping[str, Any]]) -> list[int]:
        indices: list[int] = []
        for match in matches:
            identity = id(match["pred_feature"])
            if identity not in pred_index_by_identity:
                raise RuntimeError("upstream returned a prediction outside its input occurrences")
            indices.append(pred_index_by_identity[identity])
        return indices

    full_selected = selected_indices(full_matches)
    previous_selected: list[int] = []
    selected_by_gt: list[tuple[int, Mapping[str, Any], int]] = []
    for gt_index in range(len(gt_features)):
        prefix_matches = module.calculate_centroid_distance(
            list(gt_features[: gt_index + 1]), list(pred_features)
        )
        prefix_selected = selected_indices(prefix_matches)
        if prefix_selected == previous_selected:
            continue
        if (
            len(prefix_selected) != len(previous_selected) + 1
            or prefix_selected[:-1] != previous_selected
        ):
            raise RuntimeError("upstream prefix execution changed an earlier match decision")
        selected_by_gt.append((gt_index, prefix_matches[-1], prefix_selected[-1]))
        previous_selected = prefix_selected
    if previous_selected != full_selected:
        raise RuntimeError("upstream full and prefix match sequences disagree")

    available_by_class: dict[str, list[int]] = {}
    for pred_index, feature in enumerate(pred_features):
        available_by_class.setdefault(str(feature["category"]), []).append(pred_index)

    matches: list[dict[str, Any]] = []
    consumed_indices: list[int] = []
    for gt_index, upstream_match, selected_index in selected_by_gt:
        selected_feature = upstream_match["pred_feature"]
        category = str(selected_feature["category"])
        available = available_by_class.get(category, [])
        consumed_index: int | None = None
        for position, candidate_index in enumerate(available):
            if np.array_equal(
                pred_features[candidate_index]["centroid"],
                selected_feature["centroid"],
            ):
                consumed_index = available.pop(position)
                break
        if consumed_index is None:
            raise RuntimeError("upstream consumption could not be bound to an input occurrence")
        consumed_indices.append(consumed_index)
        matches.append(
            {
                "gt": _canonical_gt_identity(gt_features[gt_index], gt_index),
                "selected_prediction": _canonical_prediction_identity(
                    pred_features[selected_index], selected_index
                ),
                "distance": float(upstream_match["distance"]),
                "consumed_prediction": _canonical_prediction_identity(
                    pred_features[consumed_index], consumed_index
                ),
            }
        )
    return {
        "matches": matches,
        "matched_gt_indices": [item[0] for item in selected_by_gt],
        "selected_prediction_indices": full_selected,
        "consumed_prediction_indices": consumed_indices,
    }


def _scores_from_counts(
    counts: Mapping[str, Mapping[str, int]], classes: Sequence[str]
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    micro_tp = micro_fp = micro_fn = 0
    active: list[str] = []
    for label in classes:
        tp = int(counts[label]["TP"])
        fp = int(counts[label]["FP"])
        fn = int(counts[label]["FN"])
        micro_tp += tp
        micro_fp += fp
        micro_fn += fn
        if tp + fp + fn:
            active.append(label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        result[label] = {
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    micro_precision = micro_tp / (micro_tp + micro_fp) if micro_tp + micro_fp else 0.0
    micro_recall = micro_tp / (micro_tp + micro_fn) if micro_tp + micro_fn else 0.0
    micro_f1 = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if micro_precision + micro_recall
        else 0.0
    )
    result["micro"] = {
        "precision": micro_precision,
        "recall": micro_recall,
        "f1": micro_f1,
    }
    result["macro"] = {
        "f1": float(np.mean([result[label]["f1"] for label in active]))
        if active
        else 0.0
    }
    return result


def _sanitize_raw(value: object, path: str = "") -> tuple[object, dict[str, str]]:
    special: dict[str, str] = {}
    if isinstance(value, Mapping):
        clean: dict[str, object] = {}
        for key, item in value.items():
            child_path = f"{path}.{key}" if path else str(key)
            clean[str(key)], child = _sanitize_raw(item, child_path)
            special.update(child)
        return clean, special
    if isinstance(value, (list, tuple)):
        clean_list: list[object] = []
        for index, item in enumerate(value):
            clean, child = _sanitize_raw(item, f"{path}[{index}]")
            clean_list.append(clean)
            special.update(child)
        return clean_list, special
    if isinstance(value, (np.integer, int)):
        return int(value), special
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if math.isnan(number):
            special[path] = "NaN"
            return "NaN", special
        if math.isinf(number):
            label = "Infinity" if number > 0 else "-Infinity"
            special[path] = label
            return label, special
        return number, special
    return value, special


def _raw_matches_project(
    raw: Mapping[str, Any], scores: Mapping[str, Any], observed: Sequence[str]
) -> bool:
    for label in observed:
        if label not in raw:
            return False
        for raw_key, project_key in (
            ("TP", "TP"),
            ("FP", "FP"),
            ("FN", "FN"),
            ("precision", "precision"),
            ("recall", "recall"),
            ("f1_score", "f1"),
        ):
            left = float(raw[label][raw_key])
            right = float(scores[label][project_key])
            if not math.isclose(left, right, rel_tol=0.0, abs_tol=FLOAT_TOLERANCE):
                return False
    for raw_key, project_key in (
        ("precision", "precision"),
        ("recall", "recall"),
        ("f1_score", "f1"),
    ):
        if not math.isclose(
            float(raw["micro"][raw_key]),
            float(scores["micro"][project_key]),
            rel_tol=0.0,
            abs_tol=FLOAT_TOLERANCE,
        ):
            return False
    raw_macro = float(raw["macro"]["f1_score"])
    project_macro = float(scores["macro"]["f1"])
    return (math.isnan(raw_macro) and not observed) or math.isclose(
        raw_macro, project_macro, rel_tol=0.0, abs_tol=FLOAT_TOLERANCE
    )


def _evaluate_nuclei_with_module(
    track: int,
    sample_id: str,
    ground_truth_payload: Mapping[str, Any],
    prediction_payload: Mapping[str, Any],
    module: types.ModuleType,
    *,
    exact_reference_trace: bool = False,
    exact_reference_coverage: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    spec = get_evaluator_spec("nuclei", track=track)
    classes = list(spec.class_order)
    gt = _features(ground_truth_payload, f"{sample_id}_gt.json")
    pred = _features(prediction_payload, f"{sample_id}_pred.json")
    unknown = sorted(
        ({str(item["category"]) for item in gt + pred}) - set(classes)
    )
    if unknown:
        raise ValueError(f"payload contains classes outside track {track}: {unknown}")
    trace = _pinned_match_trace(gt, pred)
    tp = Counter(str(gt[item["gt_index"]]["category"]) for item in trace["matches"])
    gt_count = Counter(str(item["category"]) for item in gt)
    pred_count = Counter(str(item["category"]) for item in pred)
    counts = {
        label: {
            "TP": int(tp[label]),
            "FP": int(pred_count[label] - tp[label]),
            "FN": int(gt_count[label] - tp[label]),
        }
        for label in classes
    }
    scores = _scores_from_counts(counts, classes)
    upstream_gt = module.extract_features_from_json(
        dict(ground_truth_payload), f"{sample_id}_gt.json"
    )
    upstream_pred = module.extract_features_from_json(
        dict(prediction_payload), f"{sample_id}_pred.json"
    )
    raw_matches = module.calculate_centroid_distance(upstream_gt, upstream_pred)
    local_match_trace = _canonical_local_match_trace(trace, gt, pred)
    upstream_match_trace: dict[str, Any] | None = None
    exact_match_trace_parity: bool | None = None
    if exact_reference_trace:
        upstream_match_trace = _canonical_upstream_match_trace(
            module, upstream_gt, upstream_pred, raw_matches
        )
        exact_match_trace_parity = _arrays_equal(
            upstream_match_trace, local_match_trace
        )
        if not exact_match_trace_parity:
            raise RuntimeError(
                "project adapter diverged from pinned upstream match decisions"
            )
    with warnings.catch_warnings():
        # The pinned all-empty path intentionally computes np.mean([]), yielding
        # NaN.  Preserve that value in raw_special_values without leaking the
        # upstream RuntimeWarning into every project evaluation.
        warnings.simplefilter("ignore", RuntimeWarning)
        raw = module.calculate_classification_metrics(raw_matches, upstream_gt, upstream_pred)
    raw_clean, raw_special = _sanitize_raw(raw)
    observed = sorted(set(gt_count) | set(pred_count))
    if not _raw_matches_project(raw, scores, observed):
        raise RuntimeError("project adapter diverged from pinned upstream nuclei metrics")
    return {
        "sample_id": sample_id,
        "input_fingerprints": _input_fingerprints(
            ground_truth_payload, prediction_payload
        ),
        "identity": {
            "track": track,
            "repository_url": spec.repository_url,
            "upstream_commit": spec.upstream_commit,
            "source_sha256": spec.source_sha256,
            "matching_radius_pixels": MATCHING_RADIUS,
            "class_order": classes,
            "aggregation_method": spec.aggregation_method.value,
            "metric_schema_version": spec.metric_schema_version,
            "evaluator_revision": spec.evaluator_revision,
        },
        "counts": counts,
        "scores": scores,
        "active_classes": [label for label in classes if label in observed],
        "match_trace": trace,
        "upstream_match_trace": upstream_match_trace,
        "local_match_trace": local_match_trace,
        "exact_match_trace_parity": exact_match_trace_parity,
        "exact_reference_trace_checked": exact_reference_trace,
        "exact_reference_coverage": (
            dict(exact_reference_coverage)
            if exact_reference_coverage is not None
            else None
        ),
        "raw_upstream": raw_clean,
        "raw_special_values": raw_special,
        "parity": True,
        "tolerance": FLOAT_TOLERANCE,
    }


def evaluate_nuclei_payload(
    *,
    track: int,
    sample_id: str,
    ground_truth_payload: Mapping[str, Any],
    prediction_payload: Mapping[str, Any],
    root: str | Path | None = None,
    exact_reference_coverage: Mapping[str, Any] | VerifiedReferenceCoverage | None = None,
) -> dict[str, Any]:
    """Evaluate one production ROI with exactly one pinned matcher execution."""

    root_path = Path(root or _default_root()).resolve()
    module = _load_vendor_module(root_path, track, "eval_nuclei.py")
    coverage = _validated_reference_coverage(
        exact_reference_coverage, root_path, track
    )
    return _evaluate_nuclei_with_module(
        track,
        sample_id,
        ground_truth_payload,
        prediction_payload,
        module,
        exact_reference_trace=False,
        exact_reference_coverage=coverage,
    )


def evaluate_nuclei_payload_reference(
    *,
    track: int,
    sample_id: str,
    ground_truth_payload: Mapping[str, Any],
    prediction_payload: Mapping[str, Any],
    root: str | Path | None = None,
) -> dict[str, Any]:
    """Opt-in synthetic reference proof with exact upstream prefix replay."""

    root_path = Path(root or _default_root()).resolve()
    module = _load_vendor_module(root_path, track, "eval_nuclei.py")
    coverage = load_exact_reference_coverage(root_path, track)
    return _evaluate_nuclei_with_module(
        track,
        sample_id,
        ground_truth_payload,
        prediction_payload,
        module,
        exact_reference_trace=True,
        exact_reference_coverage=coverage,
    )


def aggregate_nuclei_results(
    results: Sequence[Mapping[str, Any]], classes: Sequence[str]
) -> dict[str, Any]:
    if not results:
        raise ValueError("at least one ROI result is required")
    active = [
        label
        for label in classes
        if any(label in result["active_classes"] for result in results)
    ]
    if active:
        f1_per_class = {
            label: float(np.mean([result["scores"][label]["f1"] for result in results]))
            for label in active
        }
        precision_per_class = {
            label: float(
                np.mean([result["scores"][label]["precision"] for result in results])
            )
            for label in active
        }
        recall_per_class = {
            label: float(
                np.mean([result["scores"][label]["recall"] for result in results])
            )
            for label in active
        }
        official: dict[str, Any] = {
            "aggregation_method": "official_per_roi",
            "samples": len(results),
            "f1_per_class": f1_per_class,
            "precision_per_class": precision_per_class,
            "recall_per_class": recall_per_class,
            "macro_f1": float(np.mean(list(f1_per_class.values()))),
            "mean_roi_micro_f1": float(
                np.mean([result["scores"]["micro"]["f1"] for result in results])
            ),
            "raw_status": "finite",
        }
    else:
        official = {
            "aggregation_method": "official_per_roi",
            "samples": len(results),
            "f1_per_class": {},
            "precision_per_class": {},
            "recall_per_class": {},
            "macro_f1": 0.0,
            "mean_roi_micro_f1": 0.0,
            "raw_status": "undefined_no_observed_classes_project_normalized_to_zero",
        }
    counts = {label: {"TP": 0, "FP": 0, "FN": 0} for label in classes}
    for result in results:
        for label in classes:
            for key in ("TP", "FP", "FN"):
                counts[label][key] += int(result["counts"][label][key])
    aggregate = _scores_from_counts(counts, classes)
    return {
        "official_per_roi": official,
        "aggregate_counts": aggregate,
        "project_normalized": aggregate,
    }


def aggregate_nuclei_report_results(
    results: Sequence[Mapping[str, Any]], classes: Sequence[str]
) -> dict[str, Any]:
    """Return the established production headline JSON from adapter results."""

    normalized = aggregate_nuclei_results(results, classes)
    official = dict(normalized["official_per_roi"])
    if not official["f1_per_class"]:
        raise ValueError("official aggregation requires at least one observed nuclei class")
    official.pop("raw_status", None)
    counts = {label: {key: 0 for key in ("TP", "FP", "FN")} for label in classes}
    for result in results:
        for label in classes:
            for key in ("TP", "FP", "FN"):
                counts[label][key] += int(result["counts"][label][key])
    return {
        "official_per_roi": official,
        "aggregate_counts": nuclei_scores_from_counts(counts, list(classes)),
    }


def _polygon(label: str, x: float, y: float, score: float = 1.0) -> dict[str, Any]:
    return {
        "name": label,
        "score": score,
        "path_points": [
            [x - 1.0, y - 1.0, 0.0],
            [x + 1.0, y - 1.0, 0.0],
            [x, y + 2.0, 0.0],
        ],
    }


def _payload(*polygons: Mapping[str, Any]) -> dict[str, Any]:
    return {"type": "Multiple polygons", "polygons": [dict(item) for item in polygons]}


def _nuclei_case_payloads(track: int) -> dict[str, list[tuple[str, dict[str, Any], dict[str, Any]]]]:
    classes = list(get_evaluator_spec("nuclei", track=track).class_order)
    a, b = classes[:2]
    nine_gt = [_polygon(a, float(index * 100), 0.0) for index in range(9)]
    permutation_rois = [
        ("perm-a", _payload(_polygon(a, 0, 0)), _payload(_polygon(a, 0, 0))),
        ("perm-b", _payload(_polygon(a, 100, 0)), _payload()),
    ]
    return {
        "perfect_single_class_match": [
            ("perfect", _payload(_polygon(a, 0, 0)), _payload(_polygon(a, 0, 0)))
        ],
        "configured_class_absent_in_one_roi": [
            ("present-a", _payload(_polygon(a, 0, 0)), _payload(_polygon(a, 0, 0))),
            ("present-b", _payload(_polygon(b, 50, 0)), _payload(_polygon(b, 50, 0))),
        ],
        "strict_radius_boundary": [
            (
                "radius",
                _payload(_polygon(a, 0, 0), _polygon(a, 100, 0)),
                _payload(_polygon(a, 15.0, 0), _polygon(a, 114.999, 0)),
            )
        ],
        "higher_confidence_farther_wins": [
            (
                "confidence",
                _payload(_polygon(a, 0, 0)),
                _payload(_polygon(a, 1, 0, 0.1), _polygon(a, 10, 0, 0.9)),
            )
        ],
        "equal_confidence_smaller_distance": [
            (
                "distance",
                _payload(_polygon(a, 0, 0)),
                _payload(_polygon(a, 10, 0, 0.5), _polygon(a, 2, 0, 0.5)),
            )
        ],
        "stable_complete_tie": [
            (
                "stable",
                _payload(_polygon(a, 0, 0)),
                _payload(_polygon(a, -5, 0, 0.5), _polygon(a, 5, 0, 0.5)),
            )
        ],
        "duplicate_predictions": [
            (
                "duplicates",
                _payload(_polygon(a, 0, 0)),
                _payload(_polygon(a, 0, 0), _polygon(a, 0, 0)),
            )
        ],
        "duplicate_centroids_unequal_scores": [
            (
                "duplicate-score",
                _payload(_polygon(a, 0, 0)),
                _payload(_polygon(a, 0, 0, 0.1), _polygon(a, 0, 0, 0.9)),
            )
        ],
        "empty_predictions": [("empty-pred", _payload(_polygon(a, 0, 0)), _payload())],
        "empty_ground_truth": [("empty-gt", _payload(), _payload(_polygon(a, 0, 0)))],
        "all_empty_raw": [("all-empty", _payload(), _payload())],
        "wrong_class_nearby": [
            ("wrong-class", _payload(_polygon(a, 0, 0)), _payload(_polygon(b, 0, 0)))
        ],
        "multi_roi_aggregation_divergence": [
            ("diverge-perfect", _payload(_polygon(a, 0, 0)), _payload(_polygon(a, 0, 0))),
            ("diverge-missed", _payload(*nine_gt), _payload()),
        ],
        "roi_order_permutation": permutation_rois,
    }


def _nuclei_case_payloads_v2(
    track: int,
) -> dict[str, list[tuple[str, dict[str, Any], dict[str, Any]]]]:
    cases = _nuclei_case_payloads(track)
    label = list(get_evaluator_spec("nuclei", track=track).class_order)[0]
    cases["duplicate_centroids_unequal_scores"] = [
        (
            "duplicate-score-two-gt",
            _payload(_polygon(label, 0, 0), _polygon(label, 0, 0)),
            _payload(
                _polygon(label, 0, 0, 0.1),
                _polygon(label, 0, 0, 0.9),
            ),
        )
    ]
    return cases


def _arrays_equal(left: object, right: object) -> bool:
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return set(left) == set(right) and all(_arrays_equal(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_arrays_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=FLOAT_TOLERANCE)
    return left == right


def _project_tissue(
    gt_masks: Sequence[np.ndarray], pred_masks: Sequence[np.ndarray]
) -> tuple[dict[str, float], dict[str, float]]:
    names = [TISSUE_ID_TO_NAME[index] for index in range(1, 6)]
    per_roi_scores: list[dict[str, float]] = []
    for gt, pred in zip(gt_masks, pred_masks):
        scores: dict[str, float] = {}
        for category, name in zip(range(1, 6), names):
            left = gt == category
            right = pred == category
            if not np.any(left) and not np.any(right):
                score = 1.0
            else:
                intersection = int(np.sum(left & right))
                union = int(np.sum(left)) + int(np.sum(right))
                score = (2 * intersection + OFFICIAL_TISSUE_EPSILON) / (
                    union + OFFICIAL_TISSUE_EPSILON
                )
            scores[name] = float(score)
        per_roi_scores.append(scores)
    micro: dict[str, float] = {}
    for category, name in zip(range(1, 6), names):
        intersection = sum(int(np.sum((gt == category) & (pred == category))) for gt, pred in zip(gt_masks, pred_masks))
        union = sum(int(np.sum(gt == category)) + int(np.sum(pred == category)) for gt, pred in zip(gt_masks, pred_masks))
        score = (2 * intersection + OFFICIAL_TISSUE_EPSILON) / (union + OFFICIAL_TISSUE_EPSILON)
        if intersection == 0:
            score = 0.0
        micro[name] = float(score)
    micro["average_micro_dice"] = float(np.mean(list(micro.values())))
    return per_roi_scores[0], micro


def _reference_tissue(
    module: types.ModuleType,
    gt_masks: Sequence[np.ndarray],
    pred_masks: Sequence[np.ndarray],
) -> tuple[dict[str, float], dict[str, float]]:
    with tempfile.TemporaryDirectory(prefix="puma-tissue-parity-") as directory:
        root = Path(directory)
        gt_root = root / "gt"
        pred_root = root / "pred"
        gt_root.mkdir()
        pred_root.mkdir()
        inputs: list[str] = []
        mapping: dict[str, str] = {}
        per_roi: dict[str, float] | None = None
        for index, (gt, pred) in enumerate(zip(gt_masks, pred_masks)):
            gt_name = f"gt-{index}.tif"
            pred_name = f"pred-{index}.tif"
            gt_path = gt_root / gt_name
            pred_path = pred_root / pred_name
            Image.fromarray(gt.astype(np.uint8)).save(gt_path)
            Image.fromarray(pred.astype(np.uint8)).save(pred_path)
            current = module.calculate_dice_score_with_masks(
                gt_path, pred_path, (gt.shape[1], gt.shape[0])
            )
            if per_roi is None:
                per_roi = {key: float(value) for key, value in current.items()}
            inputs.append(pred_path.as_posix())
            mapping[pred_name] = gt_name
        micro_raw = module.calculate_micro_dice_score_with_masks(
            str(gt_root), inputs, (gt_masks[0].shape[1], gt_masks[0].shape[0]), mapping
        )
        return per_roi or {}, {key: float(value) for key, value in micro_raw.items()}


def _tissue_cases() -> dict[str, tuple[list[np.ndarray], list[np.ndarray]]]:
    zero = np.zeros((4, 5), dtype=np.uint8)
    one = zero.copy()
    one[0, 0] = 1
    two = zero.copy()
    two[0, 0] = 2
    all_five = zero.copy()
    all_five[0, :] = np.arange(1, 6, dtype=np.uint8)
    return {
        "perfect_masks": ([one], [one.copy()]),
        "wrong_class": ([one], [two]),
        "one_sided_absence": ([one], [zero.copy()]),
        "both_sided_absence": ([zero.copy()], [zero.copy()]),
        "all_five_foreground_classes": ([all_five], [all_five.copy()]),
        "micro_aggregation_order": (
            [one, one.copy()],
            [one.copy(), zero.copy()],
        ),
    }


def build_official_parity_fixture(
    *, tracks: Iterable[int] = (1, 2), root: str | Path | None = None
) -> dict[str, Any]:
    root_path = Path(root or _default_root()).resolve()
    vendor = _verify_vendor_manifest_cached(root_path)
    requested = tuple(tracks)
    fixture: dict[str, Any] = {
        "schema_version": PARITY_FIXTURE_SCHEMA,
        "retrieval_date": "2026-07-16",
        "matching_radius_pixels": MATCHING_RADIUS,
        "floating_tolerance": FLOAT_TOLERANCE,
        "vendor_manifest_fingerprint": vendor["manifest_fingerprint"],
        "tracks": {},
    }
    for track in requested:
        if track not in EXPECTED_TRACKS:
            raise ValueError(f"unsupported track {track}")
        nuclei_module = _load_vendor_module(root_path, track, "eval_nuclei.py")
        tissue_module = _load_vendor_module(root_path, track, "evaluate_tissue.py")
        classes = list(get_evaluator_spec("nuclei", track=track).class_order)
        nuclei_cases: dict[str, Any] = {}
        for name, rois in _nuclei_case_payloads(track).items():
            roi_results = [
                _evaluate_nuclei_with_module(
                    track,
                    sample_id,
                    gt,
                    pred,
                    nuclei_module,
                    exact_reference_trace=True,
                )
                for sample_id, gt, pred in rois
            ]
            aggregation = aggregate_nuclei_results(roi_results, classes)
            raw_special: dict[str, str] = {}
            for result in roi_results:
                raw_special.update(result["raw_special_values"])
            case: dict[str, Any] = {
                "parity": all(result["parity"] for result in roi_results),
                "tolerance": FLOAT_TOLERANCE,
                "sample_ids": [result["sample_id"] for result in roi_results],
                "normalized_results": aggregation,
                "exact_raw_special_values": raw_special,
                "per_roi": [
                    {
                        "sample_id": result["sample_id"],
                        "counts": result["counts"],
                        "scores": result["scores"],
                        "raw_upstream": result["raw_upstream"],
                    }
                    for result in roi_results
                ],
                "match_trace": roi_results[0]["match_trace"],
            }
            if name == "roi_order_permutation":
                reverse = aggregate_nuclei_results(list(reversed(roi_results)), classes)
                case["permutation_invariant"] = _arrays_equal(aggregation, reverse)
                case["sample_ids_preserved"] = sorted(case["sample_ids"]) == sorted(
                    result["sample_id"] for result in reversed(roi_results)
                )
            nuclei_cases[name] = case

        tissue_cases: dict[str, Any] = {}
        for name, (gt_masks, pred_masks) in _tissue_cases().items():
            project_per_roi, project_micro = _project_tissue(gt_masks, pred_masks)
            reference_per_roi, reference_micro = _reference_tissue(
                tissue_module, gt_masks, pred_masks
            )
            parity = _arrays_equal(project_per_roi, reference_per_roi) and _arrays_equal(
                project_micro, reference_micro
            )
            case = {
                "parity": parity,
                "official_epsilon": OFFICIAL_TISSUE_EPSILON,
                "intersection_zero_micro_override": True,
                "per_roi": reference_per_roi,
                "micro": reference_micro,
            }
            if name == "micro_aggregation_order":
                _, reverse_micro = _reference_tissue(
                    tissue_module, list(reversed(gt_masks)), list(reversed(pred_masks))
                )
                case["roi_order_invariant"] = _arrays_equal(reference_micro, reverse_micro)
            tissue_cases[name] = case
        fixture["tracks"][str(track)] = {
            "repository_url": EXPECTED_TRACKS[track]["repository_url"],
            "commit": EXPECTED_TRACKS[track]["commit"],
            "source_hashes": EXPECTED_TRACKS[track]["files"],
            "class_order": classes,
            "nuclei_cases": nuclei_cases,
            "tissue_cases": tissue_cases,
        }
    fixture["fixture_fingerprint"] = parity_fixture_fingerprint(fixture)
    return fixture


def build_official_parity_fixture_v2(
    *, tracks: Iterable[int] = (1, 2), root: str | Path | None = None
) -> dict[str, Any]:
    """Build exact decision-identity parity evidence without altering fixture v1."""

    root_path = Path(root or _default_root()).resolve()
    vendor = _verify_vendor_manifest_cached(root_path)
    fixture_v1_path = root_path / "tests" / "fixtures" / "official_evaluator_parity.json"
    if not fixture_v1_path.is_file():
        raise ParityFixtureError(f"superseded fixture v1 is missing: {fixture_v1_path}")
    fixture: dict[str, Any] = {
        "schema_version": PARITY_FIXTURE_V2_SCHEMA,
        "retrieval_date": "2026-07-16",
        "matching_radius_pixels": MATCHING_RADIUS,
        "floating_tolerance": FLOAT_TOLERANCE,
        "vendor_manifest_fingerprint": vendor["manifest_fingerprint"],
        "supersedes": {
            "path": "tests/fixtures/official_evaluator_parity.json",
            "schema_version": PARITY_FIXTURE_SCHEMA,
            "sha256": _sha256_bytes(fixture_v1_path.read_bytes()),
        },
        "tracks": {},
    }
    for track in tuple(tracks):
        if track not in EXPECTED_TRACKS:
            raise ValueError(f"unsupported track {track}")
        nuclei_module = _load_vendor_module(root_path, track, "eval_nuclei.py")
        tissue_module = _load_vendor_module(root_path, track, "evaluate_tissue.py")
        classes = list(get_evaluator_spec("nuclei", track=track).class_order)
        nuclei_cases: dict[str, Any] = {}
        for name, rois in _nuclei_case_payloads_v2(track).items():
            roi_results = [
                _evaluate_nuclei_with_module(
                    track,
                    sample_id,
                    gt,
                    pred,
                    nuclei_module,
                    exact_reference_trace=True,
                )
                for sample_id, gt, pred in rois
            ]
            aggregation = aggregate_nuclei_results(roi_results, classes)
            raw_special: dict[str, str] = {}
            for result in roi_results:
                raw_special.update(result["raw_special_values"])
            case: dict[str, Any] = {
                "parity": all(result["parity"] for result in roi_results),
                "exact_match_trace_parity": all(
                    result["exact_match_trace_parity"] for result in roi_results
                ),
                "tolerance": FLOAT_TOLERANCE,
                "sample_ids": [result["sample_id"] for result in roi_results],
                "normalized_results": aggregation,
                "exact_raw_special_values": raw_special,
                "per_roi": [
                    {
                        "sample_id": result["sample_id"],
                        "counts": result["counts"],
                        "scores": result["scores"],
                        "raw_upstream": result["raw_upstream"],
                        "upstream_match_trace": result["upstream_match_trace"],
                        "local_match_trace": result["local_match_trace"],
                        "exact_match_trace_parity": result[
                            "exact_match_trace_parity"
                        ],
                    }
                    for result in roi_results
                ],
            }
            if name == "roi_order_permutation":
                reverse = aggregate_nuclei_results(list(reversed(roi_results)), classes)
                case["permutation_invariant"] = _arrays_equal(aggregation, reverse)
                case["sample_ids_preserved"] = sorted(case["sample_ids"]) == sorted(
                    result["sample_id"] for result in reversed(roi_results)
                )
            nuclei_cases[name] = case

        tissue_cases: dict[str, Any] = {}
        for name, (gt_masks, pred_masks) in _tissue_cases().items():
            project_per_roi, project_micro = _project_tissue(gt_masks, pred_masks)
            reference_per_roi, reference_micro = _reference_tissue(
                tissue_module, gt_masks, pred_masks
            )
            parity = _arrays_equal(project_per_roi, reference_per_roi) and _arrays_equal(
                project_micro, reference_micro
            )
            tissue_case: dict[str, Any] = {
                "parity": parity,
                "official_epsilon": OFFICIAL_TISSUE_EPSILON,
                "intersection_zero_micro_override": True,
                "per_roi": reference_per_roi,
                "micro": reference_micro,
            }
            if name == "micro_aggregation_order":
                _, reverse_micro = _reference_tissue(
                    tissue_module, list(reversed(gt_masks)), list(reversed(pred_masks))
                )
                tissue_case["roi_order_invariant"] = _arrays_equal(
                    reference_micro, reverse_micro
                )
            tissue_cases[name] = tissue_case
        fixture["tracks"][str(track)] = {
            "repository_url": EXPECTED_TRACKS[track]["repository_url"],
            "commit": EXPECTED_TRACKS[track]["commit"],
            "source_hashes": EXPECTED_TRACKS[track]["files"],
            "class_order": classes,
            "nuclei_cases": nuclei_cases,
            "tissue_cases": tissue_cases,
        }
    fixture["fixture_fingerprint"] = parity_fixture_fingerprint(fixture)
    return fixture


def parity_fixture_fingerprint(fixture: Mapping[str, Any]) -> str:
    payload = dict(fixture)
    payload.pop("fixture_fingerprint", None)
    return _sha256_bytes(_canonical_bytes(payload))


def load_and_verify_parity_fixture(
    path: str | Path, root: str | Path | None = None
) -> dict[str, Any]:
    fixture_path = Path(path)
    try:
        fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ParityFixtureError(f"malformed parity fixture: {exc}") from exc
    if not isinstance(fixture, dict) or fixture.get("schema_version") != PARITY_FIXTURE_SCHEMA:
        raise ParityFixtureError("malformed parity fixture schema")
    observed = fixture.get("fixture_fingerprint")
    expected = parity_fixture_fingerprint(fixture)
    if observed != expected:
        raise ParityFixtureError(
            f"parity fixture fingerprint mismatch: expected {expected}, observed {observed}"
        )
    vendor = _verify_vendor_manifest_cached(Path(root or _default_root()).resolve())
    if fixture.get("vendor_manifest_fingerprint") != vendor["manifest_fingerprint"]:
        raise ParityFixtureError("parity fixture vendor fingerprint mismatch")
    return fixture


def load_and_verify_parity_fixture_v2(
    path: str | Path, root: str | Path | None = None
) -> dict[str, Any]:
    root_path = Path(root or _default_root()).resolve()
    fixture_path = Path(path)
    try:
        fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ParityFixtureError(f"malformed parity fixture v2: {exc}") from exc
    if not isinstance(fixture, dict) or fixture.get("schema_version") != PARITY_FIXTURE_V2_SCHEMA:
        raise ParityFixtureError("malformed parity fixture v2 schema")
    observed = fixture.get("fixture_fingerprint")
    expected = parity_fixture_fingerprint(fixture)
    if observed != expected:
        raise ParityFixtureError(
            f"parity fixture v2 fingerprint mismatch: expected {expected}, observed {observed}"
        )
    vendor = _verify_vendor_manifest_cached(root_path)
    if fixture.get("vendor_manifest_fingerprint") != vendor["manifest_fingerprint"]:
        raise ParityFixtureError("parity fixture v2 vendor fingerprint mismatch")
    supersedes = fixture.get("supersedes")
    expected_v1_path = root_path / "tests" / "fixtures" / "official_evaluator_parity.json"
    expected_supersedes = {
        "path": "tests/fixtures/official_evaluator_parity.json",
        "schema_version": PARITY_FIXTURE_SCHEMA,
        "sha256": _sha256_bytes(expected_v1_path.read_bytes())
        if expected_v1_path.is_file()
        else "",
    }
    if supersedes != expected_supersedes:
        raise ParityFixtureError("parity fixture v2 supersession mismatch")
    return fixture


def build_official_parity_fixture_v3(
    *, tracks: Iterable[int] = (1, 2), root: str | Path | None = None
) -> dict[str, Any]:
    """Build opt-in exact-reference evidence while preserving fixture v2."""

    root_path = Path(root or _default_root()).resolve()
    fixture_v2_path = (
        root_path / "tests" / "fixtures" / "official_evaluator_parity_v2.json"
    )
    if not fixture_v2_path.is_file():
        raise ParityFixtureError(f"superseded fixture v2 is missing: {fixture_v2_path}")
    fixture = build_official_parity_fixture_v2(tracks=tracks, root=root_path)
    fixture["schema_version"] = PARITY_FIXTURE_V3_SCHEMA
    fixture["supersedes"] = {
        "path": "tests/fixtures/official_evaluator_parity_v2.json",
        "schema_version": PARITY_FIXTURE_V2_SCHEMA,
        "sha256": _sha256_bytes(fixture_v2_path.read_bytes()),
    }
    fixture["reference_execution"] = {
        "mode": "opt_in_synthetic_reference",
        "exact_reference_trace_checked": True,
        "prefix_replay_allowed": True,
    }
    fixture["production_execution_contract"] = {
        "mode": "production_default",
        "calculate_centroid_distance_calls_per_roi": 1,
        "prefix_replay_allowed": False,
        "exact_reference_trace_checked": False,
    }
    for track_payload in fixture["tracks"].values():
        for case in track_payload["nuclei_cases"].values():
            for roi in case["per_roi"]:
                roi["exact_reference_trace_checked"] = True
    fixture["fixture_fingerprint"] = parity_fixture_fingerprint(fixture)
    return fixture


def load_and_verify_parity_fixture_v3(
    path: str | Path, root: str | Path | None = None
) -> dict[str, Any]:
    root_path = Path(root or _default_root()).resolve()
    fixture_path = Path(path)
    try:
        fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ParityFixtureError(f"malformed parity fixture v3: {exc}") from exc
    if (
        not isinstance(fixture, dict)
        or fixture.get("schema_version") != PARITY_FIXTURE_V3_SCHEMA
    ):
        raise ParityFixtureError("malformed parity fixture v3 schema")
    observed = fixture.get("fixture_fingerprint")
    expected = parity_fixture_fingerprint(fixture)
    if observed != expected:
        raise ParityFixtureError(
            f"parity fixture v3 fingerprint mismatch: expected {expected}, observed {observed}"
        )
    vendor = _verify_vendor_manifest_cached(root_path)
    if fixture.get("vendor_manifest_fingerprint") != vendor["manifest_fingerprint"]:
        raise ParityFixtureError("parity fixture v3 vendor fingerprint mismatch")
    fixture_v2_path = (
        root_path / "tests" / "fixtures" / "official_evaluator_parity_v2.json"
    )
    expected_supersedes = {
        "path": "tests/fixtures/official_evaluator_parity_v2.json",
        "schema_version": PARITY_FIXTURE_V2_SCHEMA,
        "sha256": _sha256_bytes(fixture_v2_path.read_bytes())
        if fixture_v2_path.is_file()
        else "",
    }
    if fixture.get("supersedes") != expected_supersedes:
        raise ParityFixtureError("parity fixture v3 supersession mismatch")
    expected_reference = {
        "mode": "opt_in_synthetic_reference",
        "exact_reference_trace_checked": True,
        "prefix_replay_allowed": True,
    }
    expected_production = {
        "mode": "production_default",
        "calculate_centroid_distance_calls_per_roi": 1,
        "prefix_replay_allowed": False,
        "exact_reference_trace_checked": False,
    }
    if fixture.get("reference_execution") != expected_reference:
        raise ParityFixtureError("parity fixture v3 reference execution contract mismatch")
    if fixture.get("production_execution_contract") != expected_production:
        raise ParityFixtureError("parity fixture v3 production execution contract mismatch")
    return fixture


def load_exact_reference_coverage(
    root: str | Path, track: int
) -> VerifiedReferenceCoverage:
    """Load the checked fixture provenance covering production local traces."""

    root_path = Path(root).resolve()
    fixture = load_and_verify_parity_fixture_v3(
        root_path / "tests" / "fixtures" / "official_evaluator_parity_v3.json",
        root_path,
    )
    track_payload = fixture.get("tracks", {}).get(str(track))
    if not isinstance(track_payload, Mapping):
        raise ParityFixtureError(f"parity fixture v3 does not cover track {track}")
    expected = EXPECTED_TRACKS.get(track)
    if expected is None:
        raise ValueError(f"unsupported track {track}")
    if (
        track_payload.get("commit") != expected["commit"]
        or track_payload.get("source_hashes") != expected["files"]
    ):
        raise ParityFixtureError(
            f"parity fixture v3 revision/source coverage mismatch for track {track}"
        )
    spec = get_evaluator_spec("nuclei", track=track)
    vendor = _verify_vendor_manifest_cached(root_path)
    return VerifiedReferenceCoverage(
        fixture_schema_version=PARITY_FIXTURE_V3_SCHEMA,
        fixture_fingerprint=str(fixture["fixture_fingerprint"]),
        track=track,
        evaluator_revision=spec.evaluator_revision,
        upstream_commit=spec.upstream_commit,
        source_sha256=spec.source_sha256,
        _root_identity=canonical_path_identity(root_path),
        _vendor_fingerprint=str(vendor["manifest_fingerprint"]),
    )


def _validated_reference_coverage(
    value: Mapping[str, Any] | VerifiedReferenceCoverage | None,
    root: Path,
    track: int,
) -> VerifiedReferenceCoverage:
    expected = load_exact_reference_coverage(root, track)
    if value is None:
        return expected
    if isinstance(value, VerifiedReferenceCoverage):
        if (
            value._root_identity == expected._root_identity
            and value._vendor_fingerprint == expected._vendor_fingerprint
            and dict(value) == dict(expected)
        ):
            return value
    elif isinstance(value, Mapping) and dict(value) == dict(expected):
        return expected
    raise ParityFixtureError(
        "exact reference coverage is stale, fabricated, or bound to another root/track"
    )


def _tissue_bucket(
    centroid: Sequence[float], tissue_mask: np.ndarray
) -> str:
    x, y = float(centroid[0]), float(centroid[1])
    height, width = tissue_mask.shape
    if not (0.0 <= x < width and 0.0 <= y < height):
        return "out_of_bounds"
    pixel_x = min(max(int(math.floor(x + 0.5)), 0), width - 1)
    pixel_y = min(max(int(math.floor(y + 0.5)), 0), height - 1)
    label = int(tissue_mask[pixel_y, pixel_x])
    try:
        return TISSUE_ID_TO_NAME[label]
    except KeyError as exc:
        raise DiagnosticReconstructionError(f"unknown tissue label ID {label}") from exc


def diagnostic_error_by_tissue(
    *,
    sample_id: str,
    track: int,
    ground_truth_payload: Mapping[str, Any],
    prediction_payload: Mapping[str, Any],
    ground_truth_tissue_mask: np.ndarray,
    evaluation_result: Mapping[str, Any] | None = None,
    root: str | Path | None = None,
) -> dict[str, Any]:
    mask = np.asarray(ground_truth_tissue_mask)
    if mask.ndim != 2 or mask.size == 0:
        raise DiagnosticReconstructionError("ground-truth tissue mask must be non-empty 2D")
    if not np.issubdtype(mask.dtype, np.integer):
        raise DiagnosticReconstructionError(
            "ground-truth tissue mask must use an integer dtype"
        )
    unknown_mask_ids = sorted(set(int(value) for value in np.unique(mask)) - set(TISSUE_ID_TO_NAME))
    if unknown_mask_ids:
        raise DiagnosticReconstructionError(f"unknown tissue label IDs {unknown_mask_ids}")
    if evaluation_result is None:
        evaluation = evaluate_nuclei_payload(
            track=track,
            sample_id=sample_id,
            ground_truth_payload=ground_truth_payload,
            prediction_payload=prediction_payload,
            root=root,
        )
    else:
        evaluation = evaluation_result
        identity = evaluation.get("identity")
        if not isinstance(identity, Mapping) or identity.get("track") != track:
            raise DiagnosticReconstructionError(
                "provided evaluation result track does not match diagnostic track"
            )
        if evaluation.get("sample_id") != sample_id:
            raise DiagnosticReconstructionError(
                "provided evaluation result sample does not match diagnostic sample"
            )
        expected_fingerprints = _input_fingerprints(
            ground_truth_payload, prediction_payload
        )
        if evaluation.get("input_fingerprints") != expected_fingerprints:
            raise DiagnosticReconstructionError(
                "provided evaluation result input fingerprint does not match "
                "diagnostic GT/prediction payloads"
            )
    gt = _features(ground_truth_payload, f"{sample_id}_gt.json")
    pred = _features(prediction_payload, f"{sample_id}_pred.json")
    classes = list(evaluation["identity"]["class_order"])
    buckets = list(TISSUE_ID_TO_NAME.values()) + ["out_of_bounds"]
    counts: dict[str, dict[str, dict[str, int]]] = {
        label: {bucket: {"TP": 0, "FP": 0, "FN": 0} for bucket in buckets}
        for label in classes
    }
    trace = evaluation["match_trace"]
    matched_gt = set(trace["matched_gt_indices"])
    consumed_pred = set(trace["consumed_prediction_indices"])
    for match in trace["matches"]:
        obj = gt[match["gt_index"]]
        counts[str(obj["category"])][_tissue_bucket(obj["centroid"], mask)]["TP"] += 1
    for index, obj in enumerate(gt):
        if index not in matched_gt:
            counts[str(obj["category"])][_tissue_bucket(obj["centroid"], mask)]["FN"] += 1
    for index, obj in enumerate(pred):
        if index not in consumed_pred:
            counts[str(obj["category"])][_tissue_bucket(obj["centroid"], mask)]["FP"] += 1

    by_class: dict[str, Any] = {}
    reconstruction: dict[str, Any] = {}
    overall = {"TP": 0, "FP": 0, "FN": 0}
    for label in classes:
        class_result: dict[str, Any] = {}
        totals = {key: 0 for key in ("TP", "FP", "FN")}
        for bucket in buckets:
            bucket_counts = counts[label][bucket]
            for key in totals:
                totals[key] += bucket_counts[key]
            scored = _scores_from_counts({label: bucket_counts}, [label])[label]
            class_result[bucket] = scored
        expected = evaluation["counts"][label]
        if totals != expected:
            raise DiagnosticReconstructionError(
                f"tissue buckets do not reconstruct {label}: {totals} != {expected}"
            )
        for key in overall:
            overall[key] += totals[key]
        class_result["totals"] = totals
        by_class[label] = class_result
        reconstruction[label] = {"passed": True, "expected": expected, "observed": totals}
    return {
        "diagnostic_type": "diagnostic_error_by_tissue",
        "schema_version": DIAGNOSTIC_SCHEMA,
        "sample_id": str(sample_id),
        "track": track,
        "evaluation_only": True,
        "model_input_allowed": False,
        "oof_context_manifest_allowed": False,
        "matching_identity": evaluation["identity"],
        "matching_trace": trace,
        "tissue_bucket_order": buckets,
        "pixel_assignment": {
            "coordinate_order": "x_y",
            "in_bounds_interval": "0<=x<width and 0<=y<height",
            "rounding": "floor(value+0.5)",
            "post_rounding_clipping": True,
        },
        "by_nuclei_class": by_class,
        "totals": overall,
        "reconstruction": {"passed": True, "by_nuclei_class": reconstruction},
    }
