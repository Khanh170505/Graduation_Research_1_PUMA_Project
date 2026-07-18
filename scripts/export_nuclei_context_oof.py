from __future__ import annotations

import argparse
from dataclasses import asdict
import inspect
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from puma_research.geojson_io import read_multiple_polygons
from puma_research.instance_export import sample_tissue_posterior_at_xy
from puma_research.nuclei_context import (
    CONTEXT_ARRAY_KEYS,
    MORPHOLOGY_FEATURES,
    NUCLEI_CONTEXT_CONTENT_TYPE,
    NUCLEI_CONTEXT_SCHEMA,
    normalized_entropy_rows,
    polygon_morphology,
    preflight_context_output_paths,
    validate_context_arrays,
    validate_nuclei_context_artifact,
    validate_square_polygon,
)
from puma_research.nuclei_producer import validate_nuclei_composite_checkpoint
from puma_research.path_identity import is_path_within, same_path
from puma_research.oof_producer import (
    build_verified_oof_records,
    load_verified_oof_manifest,
)
from puma_research.oof_tissue_posterior import (
    audit_tissue_posterior_oof_records,
    load_tissue_posterior_oof_manifest,
)
from puma_research.provenance import atomic_write_json, canonical_sha256, sha256_path
from puma_research.provenance_v2 import read_experiment_ledger_v2, snapshot_path_manifest
from puma_research.protocol_registry import (
    PROTOCOL_VERSION,
    get_evaluator_spec,
    split_id_for_fold,
)
from puma_research.reproducibility import RunMonitor
from scripts.audit_oof_manifest import load_ground_truth_sources

try:
    from scripts.predict_nuclei_detector import (
        choose_class_with_thresholds,
        crop_to_tensor,
        parse_class_thresholds,
    )
    from scripts.train_nuclei import build_classifier
except ModuleNotFoundError:
    from predict_nuclei_detector import (
        choose_class_with_thresholds,
        crop_to_tensor,
        parse_class_thresholds,
    )
    from train_nuclei import build_classifier


def load_checkpoint(path: Path) -> object:
    import torch

    kwargs: dict[str, object] = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = True
    return torch.load(path, **kwargs)


def load_json_object(path: Path, label: str) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is invalid JSON") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def code_content_sha256(manifest: dict[str, object]) -> str:
    entries = manifest.get("entries")
    if not isinstance(entries, list):
        raise ValueError("code manifest entries are invalid")
    return canonical_sha256(
        {
            "schema_version": "puma_prediction_code_identity_v1",
            "entries": [
                {
                    "logical_path": entry["logical_path"],
                    "sha256": entry["sha256"],
                }
                for entry in entries
            ],
        }
    )


def snapshot_exporter_sources(root: Path) -> tuple[dict[str, object], str]:
    repo = Path(__file__).resolve().parents[1]
    paths = {
        "audit_oof_manifest": repo / "scripts/audit_oof_manifest.py",
        "export_nuclei_context_oof": Path(__file__),
        "geojson_io": repo / "src/puma_research/geojson_io.py",
        "instance_export": repo / "src/puma_research/instance_export.py",
        "labels": repo / "src/puma_research/labels.py",
        "nuclei_context": repo / "src/puma_research/nuclei_context.py",
        "nuclei_producer": repo / "src/puma_research/nuclei_producer.py",
        "oof_producer": repo / "src/puma_research/oof_producer.py",
        "oof_tissue_posterior": repo / "src/puma_research/oof_tissue_posterior.py",
        "predict_nuclei_detector": repo / "scripts/predict_nuclei_detector.py",
        "path_identity": repo / "src/puma_research/path_identity.py",
        "provenance": repo / "src/puma_research/provenance.py",
        "provenance_v2": repo / "src/puma_research/provenance_v2.py",
        "protocol_registry": repo / "src/puma_research/protocol_registry.py",
        "reproducibility": repo / "src/puma_research/reproducibility.py",
        "tissue_posterior": repo / "src/puma_research/tissue_posterior.py",
        "train_nuclei": repo / "scripts/train_nuclei.py",
    }
    return snapshot_path_manifest(paths, root)


def declare_snapshot_paths(
    manifest: dict[str, object],
    *,
    physical_root: Path,
    declared_root: Path,
) -> tuple[dict[str, object], str]:
    """Rewrite temporary snapshot paths to their post-commit identities."""

    entries = manifest.get("entries")
    if not isinstance(entries, list):
        raise ValueError("exporter source manifest entries are invalid")
    declared_entries = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("exporter source manifest entry is invalid")
        source = Path(str(entry["path"])).resolve(strict=False)
        try:
            relative = source.relative_to(physical_root.resolve(strict=False))
        except ValueError as exc:
            raise ValueError("exporter source snapshot escaped temporary root") from exc
        declared_entries.append(
            {
                "logical_path": entry["logical_path"],
                "path": str((declared_root / relative).resolve(strict=False)),
                "sha256": entry["sha256"],
            }
        )
    declared = {
        "schema_version": manifest["schema_version"],
        "entries": declared_entries,
    }
    return declared, canonical_sha256(declared)


def validate_live_inference_sources(prediction_metadata: dict[str, object]) -> None:
    repo = Path(__file__).resolve().parents[1]
    manifest = prediction_metadata.get("prediction_code_manifest")
    if not isinstance(manifest, dict) or not isinstance(manifest.get("entries"), list):
        raise ValueError("base prediction code manifest is invalid")
    evidence = {
        entry.get("logical_path"): entry
        for entry in manifest["entries"]
        if isinstance(entry, dict)
    }
    live = {
        "geojson_io": repo / "src/puma_research/geojson_io.py",
        "predict_nuclei_detector": repo / "scripts/predict_nuclei_detector.py",
        "train_nuclei": repo / "scripts/train_nuclei.py",
    }
    for logical, path in live.items():
        entry = evidence.get(logical)
        if not isinstance(entry, dict) or entry.get("sha256") != sha256_path(path):
            raise ValueError(f"live inference helper differs from base snapshot: {logical}")


def empty_context_arrays(nuclei_classes: int, tissue_classes: int) -> dict[str, np.ndarray]:
    return {
        "polygon_index": np.empty((0,), dtype=np.int32),
        "centroid_xy": np.empty((0, 2), dtype=np.float32),
        "source_label_index": np.empty((0,), dtype=np.uint8),
        "source_polygon_score": np.empty((0,), dtype=np.float32),
        "nuclei_posterior": np.empty((0, nuclei_classes), dtype=np.float32),
        "nuclei_entropy": np.empty((0,), dtype=np.float32),
        "nuclei_margin": np.empty((0,), dtype=np.float32),
        "nuclei_max_probability": np.empty((0,), dtype=np.float32),
        "nuclei_source_label_probability": np.empty((0,), dtype=np.float32),
        "appearance_embedding": np.empty((0, 128), dtype=np.float16),
        "morphology": np.empty((0, len(MORPHOLOGY_FEATURES)), dtype=np.float32),
        "tissue_posterior": np.empty((0, tissue_classes), dtype=np.float32),
        "tissue_entropy": np.empty((0,), dtype=np.float32),
        "tissue_confidence": np.empty((0,), dtype=np.float32),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export strict OOF nuclei+tissue context without reading GT labels."
    )
    parser.add_argument("--producer-ledger", required=True)
    parser.add_argument("--producer-record-id", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prediction-dir", required=True)
    parser.add_argument("--tissue-oof-manifest", required=True)
    parser.add_argument("--tissue-oof-audit-report", required=True)
    parser.add_argument("--mask-oof-manifest", required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--track", type=int, choices=[1], required=True)
    parser.add_argument("--allowed-mask-root", action="append", required=True)
    parser.add_argument("--allowed-posterior-root", action="append", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()

    import torch

    if args.batch_size < 1:
        raise SystemExit("--batch-size must be positive")

    output = Path(args.output_dir).resolve(strict=False)
    temporary = output.parent / f".{output.name}.{os.getpid()}.tmp"
    if output.exists() or temporary.exists():
        raise SystemExit("Refusing to overwrite context output or temporary artifact")
    input_paths = {
        "producer_ledger": Path(args.producer_ledger).resolve(),
        "checkpoint": Path(args.checkpoint).resolve(),
        "prediction": Path(args.prediction_dir).resolve(),
        "tissue_oof_manifest": Path(args.tissue_oof_manifest).resolve(),
        "tissue_oof_audit_report": Path(args.tissue_oof_audit_report).resolve(),
        "mask_oof_manifest": Path(args.mask_oof_manifest).resolve(),
    }
    try:
        nuclei_records = build_verified_oof_records(
            producer_ledger_path=input_paths["producer_ledger"],
            producer_record_id=args.producer_record_id,
            checkpoint_path=input_paths["checkpoint"],
            prediction_path=input_paths["prediction"],
            consumer_task="nuclei_refiner",
        )
        if not nuclei_records or any(record.heldout_fold != args.fold for record in nuclei_records):
            raise ValueError("nuclei OOF records do not match requested fold")
        first_nuclei_record = nuclei_records[0]
        if any(
            record.fold_manifest_sha256 != first_nuclei_record.fold_manifest_sha256
            or not same_path(
                record.fold_manifest_path, first_nuclei_record.fold_manifest_path
            )
            for record in nuclei_records
        ):
            raise ValueError("nuclei OOF records mix authoritative fold manifests")
        input_paths["fold_manifest"] = Path(
            first_nuclei_record.fold_manifest_path
        ).resolve()

        mask_records = load_verified_oof_manifest(input_paths["mask_oof_manifest"])
        if not mask_records:
            raise ValueError("mask OOF manifest is empty")
        ledger_rows = {
            row.record_id: row
            for row in read_experiment_ledger_v2(
                input_paths["producer_ledger"], verify_paths=True
            )
        }
        tissue_manifest_entries = []
        for record in mask_records:
            producer = ledger_rows.get(record.producer_record_id)
            if producer is None:
                raise ValueError("mask producer is absent from current ledger")
            entries = producer.workspace_manifest.get("entries")
            matches = [
                entry
                for entry in entries
                if isinstance(entry, dict)
                and entry.get("logical_path") == "tissue_manifest"
            ] if isinstance(entries, list) else []
            if len(matches) != 1:
                raise ValueError("mask producer tissue manifest is not unique")
            tissue_manifest_entries.append(matches[0])
        tissue_manifest_hashes = {
            str(entry.get("sha256", "")) for entry in tissue_manifest_entries
        }
        if len(tissue_manifest_hashes) != 1:
            raise ValueError("mask OOF producers mix tissue manifests")
        input_paths["tissue_ground_truth_manifest"] = Path(
            str(tissue_manifest_entries[0]["path"])
        ).resolve()
        if sha256_path(input_paths["tissue_ground_truth_manifest"]) not in tissue_manifest_hashes:
            raise ValueError("mask producer tissue manifest path/hash mismatch")
        authoritative_folds, forbidden_sources = load_ground_truth_sources(
            input_paths["fold_manifest"],
            input_paths["tissue_ground_truth_manifest"],
        )
        frame = pd.read_csv(
            input_paths["fold_manifest"], usecols=["sample_id", "fold", "image"]
        )
        if frame["sample_id"].astype(str).duplicated().any():
            raise ValueError("authoritative manifest contains duplicate sample IDs")
        frame["sample_id"] = frame["sample_id"].astype(str)
        image_paths = dict(zip(frame["sample_id"], frame["image"].astype(str)))
        expected_sample_ids = sorted(record.sample_id for record in nuclei_records)
        authoritative_ids = sorted(
            sample_id for sample_id, fold in authoritative_folds.items() if fold == args.fold
        )
        if expected_sample_ids != authoritative_ids:
            raise ValueError("nuclei OOF sample IDs differ from authoritative fold")

        posterior_records = load_tissue_posterior_oof_manifest(
            input_paths["tissue_oof_manifest"]
        )
        live_audit = audit_tissue_posterior_oof_records(
            posterior_records,
            mask_oof_records=mask_records,
            authoritative_sample_folds=authoritative_folds,
            authoritative_image_paths=image_paths,
            allowed_mask_roots=args.allowed_mask_root,
            allowed_posterior_roots=args.allowed_posterior_root,
            forbidden_source_paths=forbidden_sources,
        )
        if not live_audit.certified:
            raise ValueError(f"live tissue OOF audit failed: {live_audit.errors}")
        audit_report = load_json_object(
            input_paths["tissue_oof_audit_report"], "tissue OOF audit report"
        )
        if audit_report.get("certified") is not True:
            raise ValueError("declared tissue OOF audit report is not certified")
        selected = [record for record in posterior_records if record.heldout_fold == args.fold]
        if len(selected) != 1:
            raise ValueError("tissue OOF manifest must contain exactly one requested fold")
        tissue_record = selected[0]
        if tissue_record.expected_sample_ids != expected_sample_ids:
            raise ValueError("tissue/nuclei OOF sample IDs differ")
        input_paths["tissue_posterior"] = Path(tissue_record.posterior_path).resolve()
        input_paths["tissue_posterior_metadata"] = Path(
            tissue_record.posterior_metadata_path
        ).resolve()
        input_paths["prediction_metadata"] = (
            input_paths["prediction"] / "prediction_metadata.json"
        )
        input_hashes = {
            name: sha256_path(path) for name, path in input_paths.items()
        }
        for root in [*args.allowed_mask_root, *args.allowed_posterior_root]:
            if any(is_path_within(source, root) for source in forbidden_sources):
                raise ValueError("allowed prediction root contains a forbidden GT source")
        preflight_context_output_paths(
            output,
            temporary,
            input_directories=(
                input_paths["prediction"],
                input_paths["tissue_posterior"],
            ),
            forbidden_source_paths=forbidden_sources,
        )

        checkpoint = load_checkpoint(input_paths["checkpoint"])
        validate_nuclei_composite_checkpoint(
            checkpoint,
            requested_fold=args.fold,
            requested_track=args.track,
            require_oof_eligible=True,
        )
        prediction_metadata = load_json_object(
            input_paths["prediction_metadata"],
            "nuclei prediction metadata",
        )
        validate_live_inference_sources(prediction_metadata)
    except (OSError, UnicodeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    classes = list(checkpoint["classes"])
    tissue_classes = list(get_evaluator_spec("tissue").class_order)
    inference_policy = checkpoint["inference_policy"]
    class_thresholds = parse_class_thresholds(
        str(inference_policy["class_thresholds"]), classes
    )
    min_class_score = float(inference_policy["min_class_score"])
    radius = float(inference_policy["polygon_radius"])
    classifier = build_classifier(len(classes))
    classifier.load_state_dict(checkpoint["classifier_model"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    classifier = classifier.to(device).eval()
    feature_extractor = classifier[:-1]
    crop_size = int(checkpoint["crop_size"])

    temporary.mkdir(parents=True, exist_ok=False)
    physical_provenance_root = temporary / "provenance"
    declared_provenance_root = output / "provenance"
    physical_code_manifest, _ = snapshot_exporter_sources(
        physical_provenance_root / "code"
    )
    code_manifest, code_fingerprint = declare_snapshot_paths(
        physical_code_manifest,
        physical_root=physical_provenance_root,
        declared_root=declared_provenance_root,
    )
    files: dict[str, object] = {}
    total_instances = 0
    with RunMonitor(device) as monitor:
        with torch.no_grad():
            for sample_id in expected_sample_ids:
                row = frame[frame["sample_id"] == sample_id].iloc[0]
                with Image.open(str(row["image"])) as source_image:
                    image = source_image.convert("RGB")
                width, height = image.size
                objects = read_multiple_polygons(
                    input_paths["prediction"] / f"{sample_id}_nuclei.json"
                )
                posterior_path = (
                    Path(tissue_record.posterior_path)
                    / f"{sample_id}_tissue_posterior.npz"
                )
                with np.load(posterior_path, allow_pickle=False) as archive:
                    tissue_map = np.asarray(archive["posterior"], dtype=np.float32)
                if tissue_map.shape != (height, width, len(tissue_classes)):
                    raise SystemExit("tissue posterior/image spatial contract mismatch")

                if not objects:
                    arrays = empty_context_arrays(len(classes), len(tissue_classes))
                else:
                    crops = []
                    centroids = []
                    source_indices = []
                    source_scores = []
                    morphologies = []
                    sampled_tissue = []
                    for polygon_index, obj in enumerate(objects):
                        if obj.label not in classes:
                            raise SystemExit("base prediction contains wrong Track 1 class")
                        centroid = validate_square_polygon(obj.points, radius=radius)
                        cx, cy = float(centroid[0]), float(centroid[1])
                        px, py = int(round(cx)), int(round(cy))
                        if px < 0 or py < 0 or px >= width or py >= height:
                            raise SystemExit("base prediction centroid is outside ROI")
                        crops.append(crop_to_tensor(image, cx, cy, crop_size))
                        centroids.append((cx, cy))
                        source_indices.append(classes.index(obj.label))
                        source_scores.append(float(obj.score))
                        morphologies.append(polygon_morphology(obj.points))
                        sampled_tissue.append(
                            sample_tissue_posterior_at_xy(tissue_map, cx, cy).astype(
                                np.float32
                            )
                        )
                    posterior_batches = []
                    embedding_batches = []
                    for start in range(0, len(crops), args.batch_size):
                        batch = torch.stack(crops[start : start + args.batch_size]).to(
                            device
                        )
                        embedding_batches.append(
                            feature_extractor(batch).cpu().numpy().astype(np.float16)
                        )
                        posterior_batches.append(
                            torch.softmax(classifier(batch), dim=1)
                            .cpu()
                            .numpy()
                            .astype(np.float32)
                        )
                    nuclei_posterior = np.concatenate(posterior_batches, axis=0)
                    source_index_array = np.asarray(source_indices, dtype=np.uint8)
                    for index, probabilities in enumerate(nuclei_posterior):
                        selected_class = choose_class_with_thresholds(
                            torch.from_numpy(probabilities),
                            classes,
                            class_thresholds,
                            default_threshold=min_class_score,
                        )
                        if selected_class is None or selected_class[0] != source_indices[index]:
                            raise SystemExit(
                                "rerun classifier selection differs from base polygon order/label"
                            )
                    sorted_probs = np.sort(nuclei_posterior, axis=1)
                    tissue_posterior = np.stack(sampled_tissue).astype(np.float32)
                    arrays = {
                        "polygon_index": np.arange(len(objects), dtype=np.int32),
                        "centroid_xy": np.asarray(centroids, dtype=np.float32),
                        "source_label_index": source_index_array,
                        "source_polygon_score": np.asarray(
                            source_scores, dtype=np.float32
                        ),
                        "nuclei_posterior": nuclei_posterior,
                        "nuclei_entropy": normalized_entropy_rows(nuclei_posterior),
                        "nuclei_margin": (
                            sorted_probs[:, -1] - sorted_probs[:, -2]
                        ).astype(np.float32),
                        "nuclei_max_probability": nuclei_posterior.max(axis=1).astype(
                            np.float32
                        ),
                        "nuclei_source_label_probability": nuclei_posterior[
                            np.arange(len(objects)), source_index_array.astype(np.int64)
                        ].astype(np.float32),
                        "appearance_embedding": np.concatenate(
                            embedding_batches, axis=0
                        ).astype(np.float16),
                        "morphology": np.stack(morphologies).astype(np.float32),
                        "tissue_posterior": tissue_posterior,
                        "tissue_entropy": normalized_entropy_rows(tissue_posterior),
                        "tissue_confidence": tissue_posterior.max(axis=1).astype(
                            np.float32
                        ),
                    }
                image.close()
                validate_context_arrays(
                    arrays,
                    rows=len(objects),
                    nuclei_classes=len(classes),
                    tissue_classes=len(tissue_classes),
                )
                filename = f"{sample_id}_nuclei_context_features.npz"
                temporary_path = temporary / filename
                np.savez_compressed(temporary_path, **arrays)
                files[sample_id] = {
                    "path": str((output / filename).resolve(strict=False)),
                    "sha256": sha256_path(temporary_path),
                    "rows": len(objects),
                    "arrays": {
                        name: {
                            "dtype": str(arrays[name].dtype),
                            "shape": list(arrays[name].shape),
                        }
                        for name in sorted(CONTEXT_ARRAY_KEYS)
                    },
                }
                total_instances += len(objects)
                print(f"{sample_id}: context nodes={len(objects)}")

    after_hashes = {name: sha256_path(path) for name, path in input_paths.items()}
    if after_hashes != input_hashes:
        raise SystemExit("an input artifact changed during context export")
    metadata = {
        "schema_version": NUCLEI_CONTEXT_SCHEMA,
        "content_type": NUCLEI_CONTEXT_CONTENT_TYPE,
        "task": "nuclei_context",
        "consumer_task": "nuclei_refiner",
        "protocol_version": PROTOCOL_VERSION,
        "fold": args.fold,
        "split_id": split_id_for_fold(args.fold),
        "track": args.track,
        "training_folds": sorted(set(range(5)) - {args.fold}),
        "sample_ids": expected_sample_ids,
        "sample_ids_sha256": canonical_sha256(
            {
                "schema_version": "puma_bound_protocol_sample_ids_v1",
                "sample_ids": expected_sample_ids,
            }
        ),
        "nuclei_class_order": classes,
        "tissue_class_order": tissue_classes,
        "embedding_dim": 128,
        "morphology_features": list(MORPHOLOGY_FEATURES),
        "checkpoint_path": str(input_paths["checkpoint"]),
        "checkpoint_sha256": input_hashes["checkpoint"],
        "checkpoint_run_id": checkpoint["run_id"],
        "config_sha256": checkpoint["config_sha256"],
        "fold_manifest_path": str(input_paths["fold_manifest"]),
        "fold_manifest_sha256": input_hashes["fold_manifest"],
        "tissue_ground_truth_manifest_path": str(
            input_paths["tissue_ground_truth_manifest"]
        ),
        "tissue_ground_truth_manifest_sha256": input_hashes[
            "tissue_ground_truth_manifest"
        ],
        "producer_ledger_path": str(input_paths["producer_ledger"]),
        "producer_ledger_sha256": input_hashes["producer_ledger"],
        "producer_record_id": first_nuclei_record.producer_record_id,
        "producer_row_sha256": first_nuclei_record.producer_row_sha256,
        "prediction_path": str(input_paths["prediction"]),
        "prediction_sha256": input_hashes["prediction"],
        "prediction_metadata_path": str(input_paths["prediction_metadata"]),
        "prediction_metadata_sha256": input_hashes["prediction_metadata"],
        "inference_policy_sha256": prediction_metadata[
            "inference_policy_sha256"
        ],
        "prediction_code_fingerprint": prediction_metadata[
            "prediction_code_fingerprint"
        ],
        "prediction_code_content_sha256": prediction_metadata[
            "prediction_code_content_sha256"
        ],
        "tissue_oof_manifest_path": str(input_paths["tissue_oof_manifest"]),
        "tissue_oof_manifest_sha256": input_hashes["tissue_oof_manifest"],
        "mask_oof_manifest_path": str(input_paths["mask_oof_manifest"]),
        "mask_oof_manifest_sha256": input_hashes["mask_oof_manifest"],
        "tissue_oof_audit_report_path": str(
            input_paths["tissue_oof_audit_report"]
        ),
        "tissue_oof_audit_report_sha256": input_hashes[
            "tissue_oof_audit_report"
        ],
        "live_tissue_oof_audit": live_audit.to_dict(),
        "tissue_posterior_record": asdict(tissue_record),
        "tissue_posterior_path": str(input_paths["tissue_posterior"]),
        "tissue_posterior_sha256": input_hashes["tissue_posterior"],
        "tissue_posterior_metadata_path": str(
            input_paths["tissue_posterior_metadata"]
        ),
        "tissue_posterior_metadata_sha256": input_hashes[
            "tissue_posterior_metadata"
        ],
        "coordinate_contract": "mean_of_four_square_vertices_then_python_round_v1",
        "crop_contract": "pil_rgb_square_black_padding_bilinear_div255_v1",
        "entropy_contract": "normalized_shannon_entropy_v1",
        "polygon_contract": "square_polygon_v1",
        "out_of_bounds_contract": "reject_v1",
        "source_polygon_score_contract": (
            "original_detector_probability_times_selected_class_probability_v1"
        ),
        "context_path": str(output),
        "files": files,
        "total_instances": total_instances,
        "exporter_code_manifest": code_manifest,
        "exporter_code_fingerprint": code_fingerprint,
        "exporter_code_content_sha256": code_content_sha256(code_manifest),
        "exporter_provenance_root": str(declared_provenance_root.resolve()),
        "runtime_seconds": monitor.stats.runtime_seconds,
        "peak_cuda_allocated_mb": monitor.stats.peak_cuda_allocated_mb,
        "peak_cuda_reserved_mb": monitor.stats.peak_cuda_reserved_mb,
        "gpu_name": monitor.stats.gpu_name,
        "input_hashes_unchanged": True,
    }
    atomic_write_json(temporary / "feature_metadata.json", metadata)
    validate_nuclei_context_artifact(
        temporary,
        declared_context_dir=output,
        expected_sample_ids=expected_sample_ids,
        fold=args.fold,
        track=args.track,
        checkpoint_path=input_paths["checkpoint"],
        checkpoint_sha256=input_hashes["checkpoint"],
        prediction_path=input_paths["prediction"],
        prediction_sha256=input_hashes["prediction"],
        tissue_posterior_path=input_paths["tissue_posterior"],
        tissue_posterior_sha256=input_hashes["tissue_posterior"],
        tissue_oof_manifest_path=input_paths["tissue_oof_manifest"],
        tissue_oof_manifest_sha256=input_hashes["tissue_oof_manifest"],
        fold_manifest_path=input_paths["fold_manifest"],
        fold_manifest_sha256=input_hashes["fold_manifest"],
        tissue_ground_truth_manifest_path=input_paths[
            "tissue_ground_truth_manifest"
        ],
        tissue_ground_truth_manifest_sha256=input_hashes[
            "tissue_ground_truth_manifest"
        ],
        producer_ledger_path=input_paths["producer_ledger"],
        producer_ledger_sha256=input_hashes["producer_ledger"],
        producer_record_id=first_nuclei_record.producer_record_id,
        producer_row_sha256=first_nuclei_record.producer_row_sha256,
        prediction_metadata_path=input_paths["prediction_metadata"],
        prediction_metadata_sha256=input_hashes["prediction_metadata"],
        mask_oof_manifest_path=input_paths["mask_oof_manifest"],
        mask_oof_manifest_sha256=input_hashes["mask_oof_manifest"],
        tissue_oof_audit_report_path=input_paths["tissue_oof_audit_report"],
        tissue_oof_audit_report_sha256=input_hashes["tissue_oof_audit_report"],
        tissue_posterior_metadata_path=input_paths["tissue_posterior_metadata"],
        tissue_posterior_metadata_sha256=input_hashes[
            "tissue_posterior_metadata"
        ],
        tissue_posterior_record=asdict(tissue_record),
    )
    temporary.replace(output)
    validate_nuclei_context_artifact(
        output,
        expected_sample_ids=expected_sample_ids,
        fold=args.fold,
        track=args.track,
        checkpoint_path=input_paths["checkpoint"],
        checkpoint_sha256=input_hashes["checkpoint"],
        prediction_path=input_paths["prediction"],
        prediction_sha256=input_hashes["prediction"],
        tissue_posterior_path=input_paths["tissue_posterior"],
        tissue_posterior_sha256=input_hashes["tissue_posterior"],
        tissue_oof_manifest_path=input_paths["tissue_oof_manifest"],
        tissue_oof_manifest_sha256=input_hashes["tissue_oof_manifest"],
        fold_manifest_path=input_paths["fold_manifest"],
        fold_manifest_sha256=input_hashes["fold_manifest"],
        tissue_ground_truth_manifest_path=input_paths[
            "tissue_ground_truth_manifest"
        ],
        tissue_ground_truth_manifest_sha256=input_hashes[
            "tissue_ground_truth_manifest"
        ],
        producer_ledger_path=input_paths["producer_ledger"],
        producer_ledger_sha256=input_hashes["producer_ledger"],
        producer_record_id=first_nuclei_record.producer_record_id,
        producer_row_sha256=first_nuclei_record.producer_row_sha256,
        prediction_metadata_path=input_paths["prediction_metadata"],
        prediction_metadata_sha256=input_hashes["prediction_metadata"],
        mask_oof_manifest_path=input_paths["mask_oof_manifest"],
        mask_oof_manifest_sha256=input_hashes["mask_oof_manifest"],
        tissue_oof_audit_report_path=input_paths["tissue_oof_audit_report"],
        tissue_oof_audit_report_sha256=input_hashes["tissue_oof_audit_report"],
        tissue_posterior_metadata_path=input_paths["tissue_posterior_metadata"],
        tissue_posterior_metadata_sha256=input_hashes[
            "tissue_posterior_metadata"
        ],
        tissue_posterior_record=asdict(tissue_record),
    )
    print(output / "feature_metadata.json")


if __name__ == "__main__":
    main()
