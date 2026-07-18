from __future__ import annotations

import argparse
import inspect
from pathlib import Path

import pandas as pd
from PIL import Image

from puma_research.geojson_io import PolygonObject, write_multiple_polygons
from puma_research.labels import get_track_spec
from puma_research.nuclei_producer import validate_nuclei_composite_checkpoint
from puma_research.provenance import atomic_write_json, canonical_sha256, sha256_path
from puma_research.provenance_v2 import snapshot_path_manifest
from puma_research.protocol_registry import (
    PROTOCOL_VERSION,
    get_evaluator_spec,
    split_id_for_fold,
)
from puma_research.reproducibility import RunMonitor
from puma_research.training import extract_local_maxima

try:
    from scripts.predict_nuclei_detector import (
        choose_class_with_thresholds,
        crop_to_tensor,
        image_to_detector_tensor,
        parse_class_thresholds,
        square_polygon,
    )
    from scripts.train_nuclei import build_classifier
    from scripts.train_nuclei_detector import build_heatmap_unet
except ModuleNotFoundError:
    from predict_nuclei_detector import (
        choose_class_with_thresholds,
        crop_to_tensor,
        image_to_detector_tensor,
        parse_class_thresholds,
        square_polygon,
    )
    from train_nuclei import build_classifier
    from train_nuclei_detector import build_heatmap_unet


def prepare_prediction_directory(path: Path) -> Path:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing prediction directory: {path}")
    path.mkdir(parents=True, exist_ok=False)
    return path


def snapshot_prediction_sources(
    snapshot_root: Path,
) -> tuple[dict[str, object], str]:
    """Snapshot every local source file used by composite inference."""

    repo_root = Path(__file__).resolve().parents[1]
    sources = {
        "geojson_io": repo_root / "src/puma_research/geojson_io.py",
        "labels": repo_root / "src/puma_research/labels.py",
        "nuclei_producer": repo_root / "src/puma_research/nuclei_producer.py",
        "predict_nuclei_composite": Path(__file__).resolve(),
        "predict_nuclei_detector": repo_root / "scripts/predict_nuclei_detector.py",
        "protocol_registry": repo_root / "src/puma_research/protocol_registry.py",
        "provenance": repo_root / "src/puma_research/provenance.py",
        "provenance_v2": repo_root / "src/puma_research/provenance_v2.py",
        "reproducibility": repo_root / "src/puma_research/reproducibility.py",
        "train_nuclei": repo_root / "scripts/train_nuclei.py",
        "train_nuclei_detector": repo_root / "scripts/train_nuclei_detector.py",
        "training": repo_root / "src/puma_research/training.py",
    }
    return snapshot_path_manifest(sources, snapshot_root)


def prediction_code_content_sha256(manifest: dict[str, object]) -> str:
    """Hash logical source identities without output-root-dependent paths."""

    entries = manifest.get("entries")
    if not isinstance(entries, list):
        raise ValueError("prediction code manifest entries are invalid")
    identity_entries = [
        {"logical_path": entry["logical_path"], "sha256": entry["sha256"]}
        for entry in entries
    ]
    return canonical_sha256(
        {
            "schema_version": "puma_prediction_code_identity_v1",
            "entries": identity_entries,
        }
    )


def prediction_provenance_root(output: Path) -> Path:
    """Keep provenance beside predictions because the OOF directory is closed-world."""

    return output.parent / f"{output.name}_prediction_provenance"


def load_trusted_checkpoint(path: Path) -> object:
    import torch

    kwargs: dict[str, object] = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = True
    return torch.load(path, **kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict strict OOF nuclei polygons from one composite producer."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", default="data/processed/folds.csv")
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--track", type=int, choices=[1, 2], required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--diagnostic-only", action="store_true")
    args = parser.parse_args()

    import torch

    checkpoint_path = Path(args.checkpoint)
    try:
        checkpoint = load_trusted_checkpoint(checkpoint_path)
        config_sha = validate_nuclei_composite_checkpoint(
            checkpoint,
            requested_fold=args.fold,
            requested_track=args.track,
            require_oof_eligible=not args.diagnostic_only,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    spec = get_track_spec(args.track)
    evaluator = get_evaluator_spec("nuclei", track=args.track)
    if bool(checkpoint["oof_eligible"]) == bool(args.diagnostic_only):
        raise SystemExit(
            "diagnostic flag must match checkpoint OOF eligibility"
        )
    if args.limit and not args.diagnostic_only:
        raise SystemExit("--limit requires --diagnostic-only")
    classes = list(checkpoint["classes"])
    inference_policy = checkpoint["inference_policy"]
    threshold = float(inference_policy["threshold"])
    min_distance = int(inference_policy["min_distance"])
    polygon_radius = float(inference_policy["polygon_radius"])
    min_class_score = float(inference_policy["min_class_score"])
    class_thresholds = parse_class_thresholds(
        str(inference_policy["class_thresholds"]), classes
    )
    manifest = pd.read_csv(args.manifest)
    valid = manifest[manifest["fold"] == args.fold].copy()
    if args.limit:
        valid = valid.head(args.limit)
    if valid.empty:
        raise SystemExit(f"No validation samples found for fold {args.fold}")
    output = Path(args.output_dir)
    provenance_root = prediction_provenance_root(output)
    if provenance_root.exists():
        raise SystemExit(
            f"Refusing to overwrite existing prediction provenance directory: "
            f"{provenance_root}"
        )
    try:
        prepare_prediction_directory(output)
    except FileExistsError as exc:
        raise SystemExit(str(exc)) from exc
    provenance_root.mkdir(parents=True, exist_ok=False)
    prediction_code_manifest, prediction_code_fingerprint = (
        snapshot_prediction_sources(provenance_root / "code")
    )
    prediction_code_content_hash = prediction_code_content_sha256(
        prediction_code_manifest
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    detector = build_heatmap_unet().to(device)
    detector.load_state_dict(checkpoint["detector_model"])
    detector.eval()
    classifier = build_classifier(len(classes)).to(device)
    classifier.load_state_dict(checkpoint["classifier_model"])
    classifier.eval()
    image_size = int(checkpoint["detector_image_size"])
    crop_size = int(checkpoint["crop_size"])
    predicted: list[str] = []
    with RunMonitor(device) as monitor:
        with torch.no_grad():
            for row in valid.itertuples(index=False):
                image = Image.open(row.image).convert("RGB")
                width, height = image.size
                x = image_to_detector_tensor(image, image_size).to(device)
                heatmap = (
                    torch.sigmoid(detector(x)).squeeze(0).squeeze(0).cpu().numpy()
                )
                peaks = extract_local_maxima(
                    heatmap,
                    threshold=threshold,
                    min_distance=min_distance,
                )
                objects: list[PolygonObject] = []
                if peaks:
                    crops = []
                    centers: list[tuple[float, float, float]] = []
                    sx = width / float(image_size)
                    sy = height / float(image_size)
                    for peak_x, peak_y, detector_score in peaks:
                        cx, cy = peak_x * sx, peak_y * sy
                        crops.append(crop_to_tensor(image, cx, cy, crop_size))
                        centers.append((cx, cy, detector_score))
                    for start in range(0, len(crops), args.batch_size):
                        batch = torch.stack(crops[start : start + args.batch_size]).to(
                            device
                        )
                        probabilities = torch.softmax(classifier(batch), dim=1).cpu()
                        for offset, probs in zip(
                            range(start, min(start + args.batch_size, len(crops))),
                            probabilities,
                        ):
                            selected = choose_class_with_thresholds(
                                probs,
                                classes,
                                class_thresholds,
                                default_threshold=min_class_score,
                            )
                            if selected is None:
                                continue
                            class_idx, class_score = selected
                            cx, cy, detector_score = centers[offset]
                            objects.append(
                                PolygonObject(
                                    label=classes[class_idx],
                                    points=square_polygon(
                                        cx, cy, polygon_radius
                                    ),
                                    score=float(detector_score)
                                    * float(class_score),
                                )
                            )
                path = output / f"{row.sample_id}_nuclei.json"
                write_multiple_polygons(path, objects)
                predicted.append(str(row.sample_id))
                print(f"{path} detections={len(objects)}")
                image.close()
    metadata = {
        "task": "nuclei",
        "track": args.track,
        "class_order": list(evaluator.class_order),
        "prediction_schema_version": "puma_nuclei_prediction_v1",
        "content_type": "nuclei_multiple_polygons_directory",
        "producer_schema_version": checkpoint["producer_schema_version"],
        "checkpoint_path": str(checkpoint_path.resolve()),
        "checkpoint_sha256": sha256_path(checkpoint_path),
        "checkpoint_run_id": checkpoint["run_id"],
        "config_sha256": config_sha,
        "protocol_version": PROTOCOL_VERSION,
        "fold": args.fold,
        "split_id": split_id_for_fold(args.fold),
        "training_folds": sorted(set(range(5)) - {args.fold}),
        "producer_record_id": checkpoint["training_record_id"],
        "base_prediction_id": checkpoint["effective_config"]["base_prediction_id"],
        "oof_eligible": checkpoint["oof_eligible"],
        "diagnostic_only": args.diagnostic_only,
        "predicted_sample_ids": sorted(predicted),
        "threshold": threshold,
        "min_distance": min_distance,
        "polygon_radius": polygon_radius,
        "min_class_score": min_class_score,
        "class_thresholds": class_thresholds,
        "classifier_batch_size": args.batch_size,
        "inference_policy": inference_policy,
        "inference_policy_sha256": canonical_sha256(inference_policy),
        "prediction_code_fingerprint": prediction_code_fingerprint,
        "prediction_code_content_sha256": prediction_code_content_hash,
        "prediction_code_manifest": prediction_code_manifest,
        "prediction_provenance_root": str(provenance_root.resolve()),
        "runtime_seconds": monitor.stats.runtime_seconds,
        "peak_cuda_allocated_mb": monitor.stats.peak_cuda_allocated_mb,
        "peak_cuda_reserved_mb": monitor.stats.peak_cuda_reserved_mb,
        "gpu_name": monitor.stats.gpu_name,
    }
    metadata_path = output / "prediction_metadata.json"
    atomic_write_json(metadata_path, metadata)
    print(metadata_path)


if __name__ == "__main__":
    main()
