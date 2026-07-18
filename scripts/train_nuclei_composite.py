from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import json
from pathlib import Path

import pandas as pd
import yaml

from puma_research.labels import get_track_spec
from puma_research.nuclei_producer import NUCLEI_COMPOSITE_CHECKPOINT_SCHEMA
from puma_research.provenance import atomic_write_json, canonical_sha256, sha256_path
from puma_research.provenance_v2 import (
    LEDGER_V2_SCHEMA,
    ExperimentRecordV2,
    append_experiment_record_v2,
    capture_environment,
    hash_tensor_state,
    preflight_experiment_ledger_v2,
    snapshot_path_manifest,
)
from puma_research.protocol_registry import (
    PROTOCOL_VERSION,
    ScoreScope,
    get_evaluator_spec,
    split_id_for_fold,
    validate_fold,
)
from puma_research.reproducibility import (
    RunMonitor,
    capture_nondeterminism_warnings,
    determinism_evidence,
    make_torch_generator,
    seed_everything,
    seed_worker,
)
from puma_research.training import (
    class_balanced_weights,
    focal_cross_entropy,
    sample_weights_from_labels,
    save_checkpoint,
)

try:
    from scripts.train_nuclei import (
        NucleiCropDataset,
        build_classifier,
        build_instance_table,
    )
    from scripts.train_nuclei_detector import (
        NucleiHeatmapDataset,
        binary_soft_dice_loss,
        build_heatmap_unet,
    )
except ModuleNotFoundError:
    from train_nuclei import NucleiCropDataset, build_classifier, build_instance_table
    from train_nuclei_detector import (
        NucleiHeatmapDataset,
        binary_soft_dice_loss,
        build_heatmap_unet,
    )


def prepare_run_directory(root: Path, run_id: str) -> Path:
    path = root / run_id
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing run directory: {path}")
    path.mkdir(parents=True, exist_ok=False)
    return path


def build_effective_config(
    file_config: dict[str, object], args: argparse.Namespace, classes: list[str]
) -> dict[str, object]:
    cli = {
        key: value
        for key, value in vars(args).items()
        if key not in {"config"}
    }
    return {
        "schema_version": "puma_nuclei_composite_effective_config_v1",
        "protocol_version": PROTOCOL_VERSION,
        "task": "nuclei",
        "file_config": file_config,
        "cli": cli,
        "config_path": str(Path(args.config).resolve()),
        "track": args.track,
        "heldout_fold": args.fold,
        "split_id": split_id_for_fold(args.fold),
        "classes": classes,
        "base_prediction_id": args.run_id,
        "parent_run_id": str(file_config.get("parent_run_id", "")),
        "selection_policy": "fixed_epochs_no_outer_fold",
        "outer_fold_labels_used_during_training": False,
        "training_folds": sorted(set(range(5)) - {args.fold}),
        "oof_eligible": not args.diagnostic_only,
        "inference_policy": {
            "threshold": args.detection_threshold,
            "min_distance": args.min_distance,
            "polygon_radius": args.polygon_radius,
            "min_class_score": args.min_class_score,
            "class_thresholds": args.class_thresholds,
        },
        "resolved_model": {
            "model_name": "tiny_heatmap_unet_plus_crop_classifier",
            "encoder_name": "internal_cnn",
            "encoder_weights": "none",
        },
    }


def validate_file_config_cli_consistency(
    config: dict[str, object], args: argparse.Namespace
) -> None:
    bindings = {
        "fold": "fold",
        "track": "track",
        "seed": "seed",
        "detector_epochs": "detector_epochs",
        "classifier_epochs": "classifier_epochs",
        "batch_size_detector": "batch_size_detector",
        "batch_size_classifier": "batch_size_classifier",
        "image_size": "image_size",
        "crop_size": "crop_size",
        "sigma": "sigma",
        "pos_weight": "pos_weight",
        "learning_rate_detector": "lr_detector",
        "learning_rate_classifier": "lr_classifier",
        "loss": "loss",
        "focal_gamma": "focal_gamma",
        "class_weight_power": "class_weight_power",
        "sampler": "sampler",
        "detection_threshold": "detection_threshold",
        "min_distance": "min_distance",
        "polygon_radius": "polygon_radius",
        "min_class_score": "min_class_score",
        "class_thresholds": "class_thresholds",
        "amp": "amp",
        "deterministic": "deterministic",
        "diagnostic_only": "diagnostic_only",
    }
    for config_key, cli_key in bindings.items():
        if config_key not in config:
            continue
        expected = config[config_key]
        actual = getattr(args, cli_key)
        if isinstance(expected, (int, float)) and not isinstance(expected, bool):
            equal = float(expected) == float(actual)
        else:
            equal = expected == actual
        if not equal:
            raise ValueError(
                f"file config/CLI mismatch for {config_key}: "
                f"expected {expected!r}, got {actual!r}"
            )


def _clone_state(model) -> dict[str, object]:
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def _combined_state(detector, classifier) -> dict[str, object]:
    state = {f"detector.{key}": value for key, value in detector.state_dict().items()}
    state.update(
        {f"classifier.{key}": value for key, value in classifier.state_dict().items()}
    )
    return state


def build_training_instances(
    manifest: pd.DataFrame,
    *,
    heldout_fold: int,
    track: int,
    train_roi_limit: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read nuclei labels only from the four training folds."""

    train_rois = manifest[manifest["fold"] != heldout_fold].copy()
    if train_roi_limit:
        train_rois = train_rois.head(train_roi_limit)
    if train_rois.empty:
        return train_rois, pd.DataFrame()
    return train_rois, build_instance_table(train_rois, track)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a provenance-bound detector+classifier nuclei producer."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--track", type=int, choices=[1, 2], required=True)
    parser.add_argument("--manifest", default="data/processed/folds.csv")
    parser.add_argument("--run-dir", default="runs/protocol_v1/nuclei")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--detector-epochs", type=int, default=10)
    parser.add_argument("--classifier-epochs", type=int, default=7)
    parser.add_argument("--batch-size-detector", type=int, default=2)
    parser.add_argument("--batch-size-classifier", type=int, default=64)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--crop-size", type=int, default=64)
    parser.add_argument("--sigma", type=float, default=2.0)
    parser.add_argument("--pos-weight", type=float, default=20.0)
    parser.add_argument("--lr-detector", type=float, default=3e-4)
    parser.add_argument("--lr-classifier", type=float, default=3e-4)
    parser.add_argument("--loss", choices=["ce", "weighted_ce", "focal"], default="focal")
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--class-weight-power", type=float, default=0.5)
    parser.add_argument("--sampler", choices=["shuffle", "class_balanced"], default="class_balanced")
    parser.add_argument("--detection-threshold", type=float, default=0.35)
    parser.add_argument("--min-distance", type=int, default=6)
    parser.add_argument("--polygon-radius", type=float, default=6.0)
    parser.add_argument("--min-class-score", type=float, default=0.0)
    parser.add_argument("--class-thresholds", default="")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--diagnostic-only", action="store_true")
    parser.add_argument("--train-roi-limit", type=int, default=0)
    parser.add_argument("--valid-roi-limit", type=int, default=0)
    parser.add_argument(
        "--evaluation-manifest",
        default="data/processed/tissue_masks/manifest_with_masks.csv",
    )
    parser.add_argument("--ledger-v2", default="reports/experiments_v2.csv")
    args = parser.parse_args()

    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, WeightedRandomSampler

    fold = validate_fold(args.fold)
    if args.track != 1:
        raise SystemExit("Track 2 composite producer remains fail-closed")
    if args.train_roi_limit and not args.diagnostic_only:
        raise SystemExit("--train-roi-limit requires --diagnostic-only")
    if args.valid_roi_limit and not args.diagnostic_only:
        raise SystemExit("--valid-roi-limit requires --diagnostic-only")
    spec = get_track_spec(args.track)
    evaluator = get_evaluator_spec("nuclei", track=args.track)
    try:
        file_config_value = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
        file_config = file_config_value or {}
        if not isinstance(file_config, dict):
            raise ValueError("file config must be a mapping")
        validate_file_config_cli_consistency(file_config, args)
    except (OSError, UnicodeError, yaml.YAMLError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    ledger = Path(args.ledger_v2)
    record_id = f"{args.run_id}:training"
    preflight_experiment_ledger_v2(ledger, record_id)
    run_dir = prepare_run_directory(Path(args.run_dir), args.run_id)
    effective = build_effective_config(file_config, args, list(spec.nuclei_classes))
    effective_sha = canonical_sha256(effective)
    effective_path = run_dir / "effective_config.json"
    atomic_write_json(effective_path, effective)
    code_paths = {
        "train_nuclei_composite": Path(__file__),
        "train_nuclei": Path(__file__).with_name("train_nuclei.py"),
        "train_nuclei_detector": Path(__file__).with_name("train_nuclei_detector.py"),
        "nuclei_producer": Path("src/puma_research/nuclei_producer.py"),
        "provenance_v2": Path("src/puma_research/provenance_v2.py"),
        "reproducibility": Path("src/puma_research/reproducibility.py"),
        "training": Path("src/puma_research/training.py"),
    }
    workspace_paths = {
        "config": Path(args.config),
        "folds": Path(args.manifest),
        "tissue_manifest": Path(args.evaluation_manifest),
    }
    code_manifest, code_fingerprint = snapshot_path_manifest(
        code_paths, run_dir / "provenance_v2" / "code"
    )
    workspace_manifest, workspace_fingerprint = snapshot_path_manifest(
        workspace_paths, run_dir / "provenance_v2" / "workspace"
    )
    immutable_config = next(
        Path(entry["path"])
        for entry in workspace_manifest["entries"]
        if entry["logical_path"] == "config"
    )
    environment, environment_fingerprint = capture_environment()
    determinism_status, known_warnings = determinism_evidence(args.deterministic)
    seed_everything(args.seed, deterministic=args.deterministic)
    generator = make_torch_generator(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_enabled = bool(args.amp and device == "cuda")

    manifest = pd.read_csv(args.manifest)
    valid_rois = manifest[manifest["fold"] == fold].copy()
    if args.valid_roi_limit:
        valid_rois = valid_rois.head(args.valid_roi_limit)
    train_rois, train_instances = build_training_instances(
        manifest,
        heldout_fold=fold,
        track=args.track,
        train_roi_limit=args.train_roi_limit,
    )
    if train_rois.empty or valid_rois.empty:
        raise SystemExit("nuclei composite train/validation split is empty")
    if train_instances.empty:
        raise SystemExit("nuclei composite training instance split is empty")

    detector = build_heatmap_unet().to(device)
    classifier = build_classifier(len(spec.nuclei_classes)).to(device)
    initialization_tensor_sha256 = hash_tensor_state(_combined_state(detector, classifier))
    detector_optimizer = torch.optim.AdamW(detector.parameters(), lr=args.lr_detector)
    classifier_optimizer = torch.optim.AdamW(
        classifier.parameters(), lr=args.lr_classifier
    )
    detector_criterion = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(args.pos_weight, dtype=torch.float32, device=device)
    )
    class_weight_values = class_balanced_weights(
        train_instances["label"].tolist(),
        spec.nuclei_classes,
        power=args.class_weight_power,
    )
    class_weights = torch.tensor(
        class_weight_values, dtype=torch.float32, device=device
    )

    def classifier_criterion(logits, target):
        if args.loss == "ce":
            return F.cross_entropy(logits, target)
        if args.loss == "weighted_ce":
            return F.cross_entropy(logits, target, weight=class_weights)
        return focal_cross_entropy(
            logits, target, weight=class_weights, gamma=args.focal_gamma
        )

    detector_train = DataLoader(
        NucleiHeatmapDataset(train_rois, args.image_size, args.sigma),
        batch_size=args.batch_size_detector,
        shuffle=True,
        num_workers=0,
        worker_init_fn=seed_worker,
        generator=generator,
    )
    classifier_dataset = NucleiCropDataset(
        train_instances, spec.nuclei_classes, args.crop_size
    )
    classifier_sampler = None
    classifier_shuffle = True
    if args.sampler == "class_balanced":
        classifier_sampler = WeightedRandomSampler(
            sample_weights_from_labels(
                train_instances["label"].tolist(), spec.nuclei_classes
            ),
            num_samples=len(train_instances),
            replacement=True,
            generator=generator,
        )
        classifier_shuffle = False
    classifier_train = DataLoader(
        classifier_dataset,
        batch_size=args.batch_size_classifier,
        shuffle=classifier_shuffle,
        sampler=classifier_sampler,
        num_workers=0,
        worker_init_fn=seed_worker,
        generator=generator if classifier_sampler is None else None,
    )
    detector_scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    classifier_scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    detector_history: list[dict[str, object]] = []
    classifier_history: list[dict[str, object]] = []

    warning_stack = ExitStack()
    observed_warnings = warning_stack.enter_context(capture_nondeterminism_warnings())
    monitor = RunMonitor(device)
    try:
        with monitor:
            for epoch in range(args.detector_epochs):
                detector.train()
                total = 0.0
                for x, y in detector_train:
                    x, y = x.to(device), y.to(device)
                    detector_optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=amp_enabled):
                        logits = detector(x)
                        loss = detector_criterion(logits, y) + binary_soft_dice_loss(
                            logits, y
                        )
                    detector_scaler.scale(loss).backward()
                    detector_scaler.step(detector_optimizer)
                    detector_scaler.update()
                    total += float(loss.item())
                row = {
                    "epoch": epoch,
                    "train_loss": total / max(len(detector_train), 1),
                }
                detector_history.append(row)
                print(json.dumps({"component": "detector", **row}))

            for epoch in range(args.classifier_epochs):
                classifier.train()
                total = 0.0
                for x, y in classifier_train:
                    x, y = x.to(device), y.to(device)
                    classifier_optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=amp_enabled):
                        loss = classifier_criterion(classifier(x), y)
                    classifier_scaler.scale(loss).backward()
                    classifier_scaler.step(classifier_optimizer)
                    classifier_scaler.update()
                    total += float(loss.item())
                row = {
                    "epoch": epoch,
                    "train_loss": total / max(len(classifier_train), 1),
                }
                classifier_history.append(row)
                print(json.dumps({"component": "classifier", **row}))
    finally:
        warning_stack.close()

    def checkpoint_payload(detector_state, classifier_state) -> dict[str, object]:
        return {
            "producer_schema_version": NUCLEI_COMPOSITE_CHECKPOINT_SCHEMA,
            "training_record_id": record_id,
            "run_id": args.run_id,
            "protocol_version": PROTOCOL_VERSION,
            "heldout_fold": fold,
            "split_id": split_id_for_fold(fold),
            "track": args.track,
            "task": "nuclei",
            "classes": list(spec.nuclei_classes),
            "effective_config": effective,
            "config_sha256": effective_sha,
            "detector_model": detector_state,
            "classifier_model": classifier_state,
            "detector_image_size": args.image_size,
            "crop_size": args.crop_size,
            "sigma": args.sigma,
            "selection_policy": "fixed_epochs_no_outer_fold",
            "outer_fold_labels_used_during_training": False,
            "training_folds": sorted(set(range(5)) - {fold}),
            "oof_eligible": not args.diagnostic_only,
            "inference_policy": effective["inference_policy"],
            "detector_history": detector_history,
            "classifier_history": classifier_history,
        }

    final_checkpoint = run_dir / "checkpoint.pt"
    save_checkpoint(
        final_checkpoint,
        checkpoint_payload(_clone_state(detector), _clone_state(classifier)),
    )
    atomic_write_json(run_dir / "detector_history.json", detector_history)
    atomic_write_json(run_dir / "classifier_history.json", classifier_history)
    final_classifier_loss = float(classifier_history[-1]["train_loss"])
    per_class: dict[str, float] = {}
    timestamp = datetime.now(timezone.utc).isoformat()
    summary = {
        "run_id": args.run_id,
        "status": "completed",
        "timestamp_utc": timestamp,
        "task": "nuclei",
        "track": args.track,
        "model_name": "tiny_heatmap_unet_plus_crop_classifier",
        "encoder_name": "internal_cnn",
        "encoder_weights": "none",
        "seed": args.seed,
        "fold": fold,
        "heldout_fold": fold,
        "split_id": split_id_for_fold(fold),
        "score_scope": ScoreScope.FAIR_CV.value,
        "aggregation_method": evaluator.aggregation_method.value,
        "base_prediction_id": args.run_id,
        "config_sha256": effective_sha,
        "runtime_seconds": monitor.stats.runtime_seconds,
        "peak_cuda_allocated_mb": monitor.stats.peak_cuda_allocated_mb,
        "peak_cuda_reserved_mb": monitor.stats.peak_cuda_reserved_mb,
        "gpu_name": monitor.stats.gpu_name,
        "primary_metric": "classifier_final_train_loss",
        "primary_score": final_classifier_loss,
        "per_class_metrics": per_class,
        "train_rois": len(train_rois),
        "valid_rois": len(valid_rois),
        "train_instances": len(train_instances),
        "outer_fold_labels_used_during_training": False,
        "selection_policy": "fixed_epochs_no_outer_fold",
        "oof_eligible": not args.diagnostic_only,
        "diagnostic_only": args.diagnostic_only,
        "artifacts": {
            "checkpoint": {
                "path": str(final_checkpoint.resolve()),
                "sha256": sha256_path(final_checkpoint),
            },
            "effective_config": {
                "path": str(effective_path.resolve()),
                "sha256": sha256_path(effective_path),
            },
        },
        "failure_reason": "",
    }
    summary_path = run_dir / "run_summary.json"
    atomic_write_json(summary_path, summary)
    all_warnings = list(known_warnings)
    for warning in observed_warnings:
        if warning not in all_warnings:
            all_warnings.append(warning)
    record = ExperimentRecordV2(
        schema_version=LEDGER_V2_SCHEMA,
        record_id=record_id,
        record_type="training",
        run_id=args.run_id,
        parent_run_id=str(file_config.get("parent_run_id", "")),
        upstream_record_id="",
        status="completed",
        timestamp_utc=timestamp,
        task="nuclei",
        track=args.track,
        model="tiny_heatmap_unet_plus_crop_classifier",
        encoder="internal_cnn",
        initialization="random",
        initialization_source_identity=f"random_seed_{args.seed}",
        initialization_state_scope="detector_model+classifier_model",
        initialization_tensor_sha256=initialization_tensor_sha256,
        initialization_source_path="",
        initialization_source_sha256="",
        seed=args.seed,
        fold=fold,
        split_id=split_id_for_fold(fold),
        score_scope=ScoreScope.FAIR_CV.value,
        aggregation_method=evaluator.aggregation_method.value,
        base_prediction_id=args.run_id,
        evaluator_revision="",
        metric_schema_version="",
        config_path=str(immutable_config),
        config_sha256=sha256_path(immutable_config),
        effective_config_path=str(effective_path.resolve()),
        effective_config_sha256=effective_sha,
        effective_config=effective,
        checkpoint_path=str(final_checkpoint.resolve()),
        checkpoint_sha256=sha256_path(final_checkpoint),
        predictions_path="",
        predictions_sha256="",
        run_summary_path=str(summary_path.resolve()),
        run_summary_sha256=sha256_path(summary_path),
        protocol_report_path="",
        protocol_report_sha256="",
        gate_path="",
        gate_sha256="",
        code_fingerprint=code_fingerprint,
        code_manifest=code_manifest,
        workspace_fingerprint=workspace_fingerprint,
        workspace_manifest=workspace_manifest,
        environment_fingerprint=environment_fingerprint,
        environment=environment,
        determinism_status=determinism_status,
        nondeterminism_warnings=all_warnings,
        runtime_seconds=monitor.stats.runtime_seconds,
        peak_cuda_allocated_mb=monitor.stats.peak_cuda_allocated_mb,
        peak_cuda_reserved_mb=monitor.stats.peak_cuda_reserved_mb,
        gpu_name=monitor.stats.gpu_name,
        primary_metric="classifier_final_train_loss",
        primary_score=final_classifier_loss,
        per_class_metrics=per_class,
        failure_reason="",
    )
    append_experiment_record_v2(ledger, record)
    print(summary_path)
    print(final_checkpoint)


if __name__ == "__main__":
    main()
