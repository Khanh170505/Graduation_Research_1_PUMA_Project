from __future__ import annotations

import argparse
import csv
import inspect
import json
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from puma_research.labels import TISSUE_ID_TO_NAME
from puma_research.provenance import (
    LEDGER_COLUMNS,
    ExperimentRecord,
    append_experiment_record,
    atomic_write_json,
    canonical_sha256,
    sha256_path,
)
from puma_research.provenance_v2 import (
    AccountingPendingError,
    LEDGER_V2_SCHEMA,
    ExperimentRecordV2,
    append_dual_experiment_records,
    capture_environment,
    hash_tensor_state,
    preflight_experiment_ledger_v2,
    raw_sha256_file,
    recover_dual_experiment_records,
    snapshot_path_manifest,
)
from puma_research.protocol_registry import (
    PROTOCOL_VERSION,
    ProtocolError,
    ScoreScope,
    get_evaluator_spec,
    split_id_for_fold,
    validate_fold,
)
from puma_research.reproducibility import (
    RunMonitor,
    RunStats,
    capture_nondeterminism_warnings,
    determinism_evidence,
    make_torch_generator,
    seed_everything,
    seed_worker,
)
from puma_research.training import (
    BestCheckpointState,
    mean_foreground_dice,
    pixel_class_weights_from_counts,
    sample_weights_from_class_presence,
    save_checkpoint,
)
from puma_research.tissue_spatial import (
    native_mixed_crop_pair,
    native_random_crop_pair,
    tiled_model_logits,
)


def prepare_run_directory(root: Path, run_id: str) -> Path:
    run_dir = root / run_id
    if run_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing run directory: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def preflight_experiment_ledger(path: Path, run_id: str) -> None:
    if path.exists() and not path.is_file():
        raise ValueError(f"experiment ledger path is not a file: {path}")

    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        return

    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != LEDGER_COLUMNS:
            raise ValueError("experiment ledger schema mismatch")
        for line_number, row in enumerate(reader, start=2):
            if None in row or any(row[name] is None for name in LEDGER_COLUMNS):
                raise ValueError(
                    f"experiment ledger malformed row at line {line_number}"
                )
            if row["run_id"] == run_id:
                raise ValueError(f"duplicate run_id: {run_id}")


def resolve_model_provenance(
    model_name: str,
    encoder_name: str,
    encoder_weights: str | None,
) -> dict[str, str]:
    model_key = model_name.lower().replace("-", "_")
    normalized_weights = (
        "none"
        if not encoder_weights or encoder_weights.lower() in {"none", "null"}
        else encoder_weights
    )
    if model_key in {"tiny_unet", "nnunet_like_unet"}:
        if normalized_weights != "none":
            raise ValueError(
                "tiny_unet does not support non-none encoder_weights"
            )
        return {
            "model_name": "tiny_unet",
            "encoder_name": "tiny_unet_internal",
            "encoder_weights": "none",
        }
    if model_key in {"unet", "smp_unet"}:
        resolved_model_name = "unet"
    elif model_key in {"deeplabv3plus", "deeplab_v3_plus", "deeplab"}:
        resolved_model_name = "deeplabv3plus"
    else:
        raise ValueError(
            f"Unsupported tissue model '{model_name}'. "
            "Use tiny_unet, unet, or deeplabv3plus."
        )
    return {
        "model_name": resolved_model_name,
        "encoder_name": encoder_name,
        "encoder_weights": normalized_weights,
    }


def build_effective_config(config: dict, args: argparse.Namespace, num_classes: int) -> dict:
    if "base_prediction_id" in config:
        base_prediction_id = config["base_prediction_id"]
    else:
        base_prediction_id = args.run_id
    if not isinstance(base_prediction_id, str) or not base_prediction_id.strip():
        raise ValueError("base_prediction_id must be a non-empty string")
    track_value = config.get("track", 1)
    if isinstance(track_value, bool) or not isinstance(track_value, (int, str)):
        raise ValueError("track must be an integer")
    try:
        track = int(track_value)
    except ValueError as exc:
        raise ValueError("track must be an integer") from exc
    parent_run_id = config.get("parent_run_id", "")
    if not isinstance(parent_run_id, str):
        raise ValueError("parent_run_id must be a string")
    resolved_model = resolve_model_provenance(
        args.model, args.encoder, args.encoder_weights
    )
    cli = {
        key: value
        for key, value in vars(args).items()
        if key != "config"
        and key != "recover_accounting_pending"
        and not (
            key == "ledger_v2"
            and (value is None or not str(value).strip())
        )
    }
    return {
        "file_config": config,
        "cli": cli,
        "config_path": str(Path(args.config).resolve()),
        "base_prediction_id": base_prediction_id.strip(),
        "track": track,
        "parent_run_id": parent_run_id,
        "resolved_model": resolved_model,
        "num_classes": num_classes,
    }


def validate_file_config_cli_consistency(
    config: dict, args: argparse.Namespace
) -> None:
    bindings = {
        "fold": "fold",
        "seed": "seed",
        "model": "model",
        "encoder": "encoder",
        "encoder_weights": "encoder_weights",
        "image_size": "image_size",
        "spatial_mode": "spatial_mode",
        "crop_policy": "crop_policy",
        "rare_crop_probability": "rare_crop_probability",
        "tile_overlap": "tile_overlap",
        "epochs": "epochs",
        "batch_size": "batch_size",
        "learning_rate": "lr",
        "loss": "loss",
        "class_weight_power": "class_weight_power",
        "max_class_weight": "max_class_weight",
        "background_weight": "background_weight",
        "rare_class_ids": "rare_class_ids",
        "rare_sampler": "rare_sampler",
        "rare_sample_boost": "rare_sample_boost",
        "amp": "amp",
        "gradient_accumulation": "gradient_accumulation",
        "deterministic": "deterministic",
    }
    for config_key, cli_key in bindings.items():
        if config_key not in config:
            continue
        if not hasattr(args, cli_key):
            raise ValueError(
                f"file config key {config_key!r} has no CLI binding {cli_key!r}"
            )
        expected = config[config_key]
        actual = getattr(args, cli_key)
        if config_key == "rare_class_ids":
            expected_value = {int(value) for value in expected}
            actual_value = parse_class_ids(str(actual))
            equal = expected_value == actual_value
        elif (
            isinstance(expected, (int, float))
            and not isinstance(expected, bool)
            and isinstance(actual, (int, float))
            and not isinstance(actual, bool)
        ):
            equal = bool(np.isclose(float(expected), float(actual), rtol=0.0, atol=1e-12))
        else:
            equal = expected == actual
        if not equal:
            raise ValueError(
                f"file config/CLI mismatch for {config_key}: "
                f"expected {expected!r}, got {actual!r}"
            )


def optimizer_step_due(batch_index: int, num_batches: int, gradient_accumulation: int) -> bool:
    if gradient_accumulation < 1:
        raise ValueError("gradient_accumulation must be at least 1")
    return (
        (batch_index + 1) % gradient_accumulation == 0
        or batch_index + 1 == num_batches
    )


def gradient_accumulation_divisor(
    batch_index: int,
    num_batches: int,
    gradient_accumulation: int,
) -> int:
    if gradient_accumulation < 1:
        raise ValueError("gradient_accumulation must be at least 1")
    if not 0 <= batch_index < num_batches:
        raise ValueError("batch_index must identify a batch in num_batches")
    group_start = (batch_index // gradient_accumulation) * gradient_accumulation
    return min(gradient_accumulation, num_batches - group_start)


class TissueDataset:
    def __init__(
        self,
        frame: pd.DataFrame,
        image_size: int,
        spatial_mode: str = "resize",
        seed: int = 2026,
        crop_policy: str = "uniform",
        rare_class_ids: set[int] | None = None,
        rare_crop_probability: float = 0.5,
    ):
        if spatial_mode not in {"resize", "native_crop", "native_full"}:
            raise ValueError(f"unsupported spatial_mode: {spatial_mode}")
        if crop_policy not in {"uniform", "rare_mixture"}:
            raise ValueError(f"unsupported crop_policy: {crop_policy}")
        if not 0.0 <= rare_crop_probability <= 1.0:
            raise ValueError(
                "rare_crop_probability must satisfy 0 <= probability <= 1"
            )
        self.frame = frame.reset_index(drop=True)
        self.image_size = image_size
        self.spatial_mode = spatial_mode
        self.crop_policy = crop_policy
        self.rare_class_ids = set() if rare_class_ids is None else set(rare_class_ids)
        self.rare_crop_probability = rare_crop_probability
        self.rng = np.random.default_rng(seed)
        self.access_log: list[dict[str, object]] = []

    def begin_epoch(self) -> None:
        self.access_log.clear()

    def schedule_hashes(self) -> dict[str, str]:
        roi_schedule = [
            {
                "sample_id": item["sample_id"],
                "row_index": item["row_index"],
            }
            for item in self.access_log
        ]
        return {
            "roi_schedule_sha256": canonical_sha256(roi_schedule),
            "spatial_schedule_sha256": canonical_sha256(self.access_log),
        }

    def crop_diagnostics(self) -> dict[str, object]:
        class_keys = [str(value) for value in sorted(self.rare_class_ids)]
        presence = {key: 0 for key in class_keys}
        pixels = {key: 0 for key in class_keys}
        target_classes = {key: 0 for key in class_keys}
        targeted_draws = 0
        uniform_draws = 0
        fallback_draws = 0
        target_hits = 0
        crops_with_any_rare = 0
        for item in self.access_log:
            if item.get("policy_draw") == "targeted":
                targeted_draws += 1
            elif item.get("policy_draw") == "uniform":
                uniform_draws += 1
            fallback_draws += int(bool(item.get("fallback", False)))
            target_hits += int(bool(item.get("target_hit", False)))
            target_class_id = item.get("target_class_id")
            if target_class_id is not None:
                target_classes[str(int(target_class_id))] += 1
            item_presence = item.get("rare_presence_by_class", {})
            item_pixels = item.get("rare_pixels_by_class", {})
            if isinstance(item_presence, dict):
                for key in class_keys:
                    presence[key] += int(item_presence.get(key, 0))
            if isinstance(item_pixels, dict):
                for key in class_keys:
                    pixels[key] += int(item_pixels.get(key, 0))
            crops_with_any_rare += int(
                isinstance(item_presence, dict)
                and any(bool(value) for value in item_presence.values())
            )
        return {
            "total_crops": len(self.access_log),
            "targeted_draws": targeted_draws,
            "uniform_draws": uniform_draws,
            "fallback_draws": fallback_draws,
            "target_hits": target_hits,
            "crops_with_any_rare": crops_with_any_rare,
            "target_class_counts": target_classes,
            "rare_presence_by_class": presence,
            "rare_pixels_by_class": pixels,
        }

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int):
        import torch

        row = self.frame.iloc[idx]
        image = Image.open(row["image"]).convert("RGB")
        mask = Image.open(row["tissue_mask"])
        crop_top = None
        crop_left = None
        if self.spatial_mode == "resize":
            image_array = np.asarray(
                image.resize(
                    (self.image_size, self.image_size), Image.Resampling.BILINEAR
                ),
                dtype=np.uint8,
            )
            mask_array = np.asarray(
                mask.resize(
                    (self.image_size, self.image_size), Image.Resampling.NEAREST
                ),
                dtype=np.int64,
            )
        elif self.spatial_mode == "native_crop":
            if self.crop_policy == "rare_mixture":
                image_array, mask_array, crop_metadata = native_mixed_crop_pair(
                    np.asarray(image, dtype=np.uint8),
                    np.asarray(mask, dtype=np.int64),
                    self.image_size,
                    self.rng,
                    rare_class_ids=self.rare_class_ids,
                    rare_crop_probability=self.rare_crop_probability,
                )
                crop_top = int(crop_metadata["crop_top"])
                crop_left = int(crop_metadata["crop_left"])
            else:
                image_array, mask_array, (crop_top, crop_left) = native_random_crop_pair(
                    np.asarray(image, dtype=np.uint8),
                    np.asarray(mask, dtype=np.int64),
                    self.image_size,
                    self.rng,
                )
        else:
            image_array = np.asarray(image, dtype=np.uint8)
            mask_array = np.asarray(mask, dtype=np.int64)
            if mask_array.shape != image_array.shape[:2]:
                raise ValueError("native image and tissue mask shapes do not match")
        sample_id = str(row.get("sample_id", idx))
        access_item: dict[str, object] = {
            "sample_id": sample_id,
            "row_index": int(idx),
            "crop_top": crop_top,
            "crop_left": crop_left,
        }
        if self.spatial_mode == "native_crop" and self.crop_policy == "rare_mixture":
            access_item.update(crop_metadata)
        self.access_log.append(access_item)
        x = image_array.astype(np.float32).transpose(2, 0, 1) / 255.0
        y = mask_array.astype(np.int64, copy=False)
        return torch.from_numpy(x), torch.from_numpy(y)


def build_tiny_unet(num_classes: int):
    import torch
    from torch import nn

    class Block(nn.Module):
        def __init__(self, in_ch: int, out_ch: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )

        def forward(self, x):
            return self.net(x)

    class TinyUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.e1 = Block(3, 32)
            self.e2 = Block(32, 64)
            self.e3 = Block(64, 128)
            self.pool = nn.MaxPool2d(2)
            self.u2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
            self.d2 = Block(128, 64)
            self.u1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
            self.d1 = Block(64, 32)
            self.head = nn.Conv2d(32, num_classes, 1)

        def forward(self, x):
            e1 = self.e1(x)
            e2 = self.e2(self.pool(e1))
            e3 = self.e3(self.pool(e2))
            d2 = self.d2(torch.cat([self.u2(e3), e2], dim=1))
            d1 = self.d1(torch.cat([self.u1(d2), e1], dim=1))
            return self.head(d1)

    return TinyUNet()


def build_tissue_model(model_name: str, encoder_name: str, num_classes: int, encoder_weights: str | None = None):
    resolved = resolve_model_provenance(model_name, encoder_name, encoder_weights)
    if resolved["model_name"] == "tiny_unet":
        return build_tiny_unet(num_classes)

    weights = (
        None
        if resolved["encoder_weights"] == "none"
        else resolved["encoder_weights"]
    )
    try:
        import segmentation_models_pytorch as smp
    except ImportError as exc:
        raise SystemExit('Missing segmentation_models_pytorch. Run: python -m pip install -e ".[train]"') from exc

    if resolved["model_name"] == "unet":
        return smp.Unet(
            encoder_name=resolved["encoder_name"],
            encoder_weights=weights,
            in_channels=3,
            classes=num_classes,
        )
    return smp.DeepLabV3Plus(
        encoder_name=resolved["encoder_name"],
        encoder_weights=weights,
        in_channels=3,
        classes=num_classes,
    )


def initialization_state_for_model(model, resolved_model: dict[str, str]):
    """Select exactly the encoder state hashed before optimizer/training."""

    if hasattr(model, "encoder"):
        return model.encoder.state_dict(), "encoder"
    if resolved_model["model_name"] == "tiny_unet":
        state = {
            name: value
            for name, value in model.state_dict().items()
            if name.startswith(("e1.", "e2.", "e3."))
        }
        return state, "tiny_unet_encoder_blocks"
    raise ValueError("could not identify model encoder initialization state")


def initialization_source_evidence(
    resolved_model: dict[str, str], seed: int
) -> tuple[str, str, str]:
    """Resolve seeded-random or pinned SMP/Hugging Face initialization evidence."""

    weights = resolved_model["encoder_weights"]
    encoder = resolved_model["encoder_name"]
    if weights == "none":
        return f"pytorch_seeded_random:seed={seed}:encoder={encoder}", "", ""
    try:
        from huggingface_hub import try_to_load_from_cache
        from segmentation_models_pytorch.encoders import encoders
    except ImportError as exc:
        raise RuntimeError("pretrained encoder source packages are unavailable") from exc
    spec = encoders.get(encoder)
    if not isinstance(spec, dict):
        raise ValueError(f"SMP encoder registry has no entry for {encoder}")
    settings = spec.get("pretrained_settings")
    setting = settings.get(weights) if isinstance(settings, dict) else None
    if not isinstance(setting, dict):
        raise ValueError(f"SMP encoder {encoder} has no pinned {weights} setting")
    repo_id = setting.get("repo_id")
    revision = setting.get("revision")
    if not isinstance(repo_id, str) or not isinstance(revision, str):
        raise ValueError("SMP pretrained source lacks repo_id/revision")
    cached = try_to_load_from_cache(
        repo_id=repo_id, filename="model.safetensors", revision=revision
    )
    if not isinstance(cached, str) or not Path(cached).is_file():
        raise FileNotFoundError(
            f"cached pinned pretrained encoder file not found: {repo_id}@{revision}"
        )
    source = str(Path(cached).resolve())
    identity = f"huggingface:{repo_id}@{revision}:model.safetensors"
    return identity, source, raw_sha256_file(source)


def multiclass_soft_dice_loss(logits, target, num_classes: int, eps: float = 1e-6):
    import torch
    import torch.nn.functional as F

    probs = torch.softmax(logits, dim=1)
    target_1h = F.one_hot(target, num_classes=num_classes).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    intersection = torch.sum(probs * target_1h, dims)
    denominator = torch.sum(probs + target_1h, dims)
    dice = (2.0 * intersection + eps) / (denominator + eps)
    return 1.0 - dice[1:].mean()


def fold_dice_scores(intersections: np.ndarray, denominators: np.ndarray, eps: float = 1e-7) -> dict[int, float]:
    scores: dict[int, float] = {}
    for class_id in range(len(intersections)):
        if denominators[class_id] == 0:
            scores[class_id] = 1.0
        else:
            scores[class_id] = float((2.0 * intersections[class_id] + eps) / (denominators[class_id] + eps))
    return scores


def load_tissue_manifest(path: str, fold_source: str = "data/processed/folds.csv") -> pd.DataFrame:
    manifest = pd.read_csv(path)
    if "fold" in manifest.columns:
        return manifest
    fold_path = Path(fold_source)
    if not fold_path.exists():
        raise SystemExit(
            f"Manifest {path} has no 'fold' column and {fold_source} does not exist. "
            "Run: python -m puma_research.cli prepare-data --data-root D:\\PUMA --output-dir data/processed --folds 5"
        )
    folds = pd.read_csv(fold_path)[["sample_id", "fold"]]
    merged = manifest.merge(folds, on="sample_id", how="left")
    if merged["fold"].isna().any():
        missing = merged.loc[merged["fold"].isna(), "sample_id"].head(5).tolist()
        raise SystemExit(f"Could not assign folds for samples: {missing}")
    return merged


def parse_class_ids(text: str) -> set[int]:
    if not text.strip():
        return set()
    return {int(part.strip()) for part in text.split(",") if part.strip()}


def scan_tissue_masks(frame: pd.DataFrame, num_classes: int) -> tuple[np.ndarray, list[set[int]]]:
    pixel_counts = np.zeros(num_classes, dtype=np.float64)
    class_presence: list[set[int]] = []
    for row in frame.itertuples(index=False):
        mask = np.asarray(Image.open(row.tissue_mask), dtype=np.int64)
        values, counts = np.unique(mask, return_counts=True)
        present = set()
        for value, count in zip(values, counts):
            class_id = int(value)
            if 0 <= class_id < num_classes:
                pixel_counts[class_id] += float(count)
                present.add(class_id)
        class_presence.append(present)
    return pixel_counts, class_presence


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a PUMA tissue segmentation baseline.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--manifest", default="data/processed/tissue_masks/manifest_with_masks.csv")
    parser.add_argument("--run-dir", default="runs/tissue")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument(
        "--spatial-mode",
        choices=["resize", "native_crop"],
        default="resize",
        help="resize preserves the legacy B1 path; native_crop uses native crops and tiled validation",
    )
    parser.add_argument(
        "--crop-policy",
        choices=["uniform", "rare_mixture"],
        default="uniform",
        help="Crop-coordinate policy for native_crop training.",
    )
    parser.add_argument(
        "--rare-crop-probability",
        type=float,
        default=0.5,
        help="Probability of a rare-targeted coordinate draw under rare_mixture.",
    )
    parser.add_argument(
        "--tile-overlap",
        type=int,
        default=128,
        help="Pixel overlap for native_crop validation/inference tiles.",
    )
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--model", default="unet", choices=["tiny_unet", "unet", "deeplabv3plus"])
    parser.add_argument("--encoder", default="resnet34")
    parser.add_argument("--encoder-weights", default="none", help="Use 'imagenet' only if you want pretrained encoder download/cache.")
    parser.add_argument("--loss", default="dice_ce", choices=["ce", "dice_ce"])
    parser.add_argument("--class-weight-power", type=float, default=0.5, help="0 disables CE class weighting.")
    parser.add_argument("--max-class-weight", type=float, default=6.0)
    parser.add_argument("--background-weight", type=float, default=0.25)
    parser.add_argument("--rare-class-ids", default="2,4,5", help="Comma-separated tissue IDs to oversample. Defaults to blood vessel, epidermis, necrosis.")
    parser.add_argument("--rare-sampler", choices=["none", "presence"], default="presence")
    parser.add_argument("--rare-sample-boost", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--limit-train-samples", type=int, default=0)
    parser.add_argument("--limit-valid-samples", type=int, default=0)
    parser.add_argument("--ledger", default="reports/experiments.csv")
    parser.add_argument(
        "--ledger-v2",
        default="",
        help="Optional puma_experiment_ledger_v2 path written in addition to --ledger.",
    )
    parser.add_argument(
        "--recover-accounting-pending",
        action="store_true",
        help=(
            "Publish the exact stored accounting-pending terminal bundle and exit "
            "without allocating a run directory or retraining."
        ),
    )
    args = parser.parse_args()

    try:
        args.fold = validate_fold(args.fold)
    except ProtocolError as exc:
        raise SystemExit(str(exc)) from exc
    if args.gradient_accumulation < 1:
        raise SystemExit("--gradient-accumulation must be at least 1")
    if not 0.0 <= args.rare_crop_probability <= 1.0:
        raise SystemExit(
            "--rare-crop-probability must satisfy 0 <= probability <= 1"
        )
    if args.crop_policy == "rare_mixture" and args.spatial_mode != "native_crop":
        raise SystemExit("--crop-policy rare_mixture requires --spatial-mode native_crop")
    if (
        args.spatial_mode == "native_crop"
        and (args.tile_overlap < 0 or args.tile_overlap >= args.image_size)
    ):
        raise SystemExit("--tile-overlap must satisfy 0 <= overlap < image-size")

    try:
        import torch
        from torch.utils.data import DataLoader, WeightedRandomSampler
    except ImportError as exc:
        raise SystemExit('Missing training dependency. Run: python -m pip install -e ".[train]"') from exc

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise SystemExit(f"Config {args.config} must contain a YAML mapping")
    try:
        validate_file_config_cli_consistency(config, args)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    num_classes = len(TISSUE_ID_TO_NAME)
    split_id = split_id_for_fold(args.fold)
    tissue_evaluator = get_evaluator_spec("tissue")
    try:
        effective_config = build_effective_config(config, args, num_classes)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    ledger_path = Path(args.ledger)
    ledger_v2_value = getattr(args, "ledger_v2", "")
    ledger_v2_path = (
        Path(str(ledger_v2_value).strip())
        if str(ledger_v2_value).strip()
        else None
    )
    v2_record_id = f"{args.run_id}:training"
    try:
        config_sha256 = canonical_sha256(effective_config)
        if args.recover_accounting_pending:
            if ledger_v2_path is None:
                raise ValueError(
                    "--recover-accounting-pending requires a non-empty --ledger-v2"
                )
            recovery_result = recover_dual_experiment_records(
                ledger_path,
                ledger_v2_path,
                Path(args.run_dir) / args.run_id / "run_summary.json",
                expected_run_id=args.run_id,
                expected_effective_config_sha256=config_sha256,
            )
            print(
                f"Accounting recovery for {args.run_id}: {recovery_result}",
                flush=True,
            )
            return
        preflight_experiment_ledger(ledger_path, args.run_id)
        if ledger_v2_path is not None:
            preflight_experiment_ledger_v2(ledger_v2_path, v2_record_id)
    except (OSError, TypeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    code_manifest: dict[str, object] = {}
    code_fingerprint = ""
    workspace_manifest: dict[str, object] = {}
    workspace_fingerprint = ""
    code_paths: dict[str, Path] = {}
    workspace_paths: dict[str, Path] = {}
    immutable_config_path = Path(args.config).resolve()
    environment: dict[str, object] = {}
    environment_fingerprint = ""
    if ledger_v2_path is not None:
        repository_root = Path(__file__).resolve().parents[1]
        code_paths = {
            "scripts/train_tissue.py": Path(__file__),
            "src/puma_research/labels.py": repository_root
            / "src"
            / "puma_research"
            / "labels.py",
            "src/puma_research/protocol_registry.py": repository_root
            / "src"
            / "puma_research"
            / "protocol_registry.py",
            "src/puma_research/provenance.py": repository_root
            / "src"
            / "puma_research"
            / "provenance.py",
            "src/puma_research/provenance_v2.py": repository_root
            / "src"
            / "puma_research"
            / "provenance_v2.py",
            "src/puma_research/reproducibility.py": repository_root
            / "src"
            / "puma_research"
            / "reproducibility.py",
            "src/puma_research/training.py": repository_root
            / "src"
            / "puma_research"
            / "training.py",
            "src/puma_research/tissue_spatial.py": repository_root
            / "src"
            / "puma_research"
            / "tissue_spatial.py",
        }
        workspace_paths = {
            "config": Path(args.config),
            "label_config": repository_root / "configs" / "puma_labels.yaml",
        }
        manifest_path = Path(args.manifest)
        if manifest_path.exists():
            workspace_paths["tissue_manifest"] = manifest_path
        folds_path = repository_root / "data" / "processed" / "folds.csv"
        if folds_path.exists():
            workspace_paths["folds"] = folds_path
        environment, environment_fingerprint = capture_environment()

    run_dir = Path(args.run_dir) / args.run_id
    amp_enabled = False
    monitor: RunMonitor | None = None
    history: list[dict[str, object]] = []
    best = BestCheckpointState(mode="max")
    class_weight_values = None
    rare_class_ids: set[int] = set()
    checkpoint_path = run_dir / "checkpoint.pt"
    best_checkpoint_path = run_dir / "best_checkpoint.pt"
    history_path = run_dir / "history.json"
    summary_path = run_dir / "run_summary.json"
    model = None
    initialization_tensor_sha256 = ""
    initialization_state_scope = ""
    initialization_source_identity = ""
    initialization_source_path = ""
    initialization_source_sha256 = ""
    warning_stack: ExitStack | None = None
    observed_nondeterminism_warnings: list[str] = []
    determinism_status, known_nondeterminism_warnings = determinism_evidence(
        args.deterministic
    )
    resolved_model = effective_config["resolved_model"]
    initialization = (
        "random"
        if resolved_model["encoder_weights"] == "none"
        else resolved_model["encoder_weights"]
    )

    def checkpoint_payload() -> dict:
        if model is None:
            raise RuntimeError("model is not initialized")
        return {
            "producer_schema_version": "puma_tissue_checkpoint_v2",
            "training_record_id": v2_record_id,
            "model": model.state_dict(),
            "config": config,
            "history": history,
            "classes": TISSUE_ID_TO_NAME,
            "num_classes": num_classes,
            "model_name": resolved_model["model_name"],
            "encoder_name": resolved_model["encoder_name"],
            "encoder_weights": resolved_model["encoder_weights"],
            "image_size": args.image_size,
            "spatial_mode": args.spatial_mode,
            "crop_policy": args.crop_policy,
            "rare_crop_probability": args.rare_crop_probability,
            "tile_overlap": args.tile_overlap,
            "loss": args.loss,
            "class_weight_power": args.class_weight_power,
            "max_class_weight": args.max_class_weight,
            "background_weight": args.background_weight,
            "class_weights": None if class_weight_values is None else {TISSUE_ID_TO_NAME[idx]: float(value) for idx, value in enumerate(class_weight_values)},
            "rare_class_ids": sorted(rare_class_ids),
            "rare_sampler": args.rare_sampler,
            "rare_sample_boost": args.rare_sample_boost,
            "best_metric_name": "valid_mean_foreground_dice",
            "best_metric": best.best_metric,
            "best_epoch": best.best_epoch,
            "run_id": args.run_id,
            "base_prediction_id": effective_config["base_prediction_id"],
            "seed": args.seed,
            "protocol_version": PROTOCOL_VERSION,
            "heldout_fold": args.fold,
            "split_id": split_id,
            "deterministic": args.deterministic,
            "amp": amp_enabled,
            "gradient_accumulation": args.gradient_accumulation,
            "effective_config": effective_config,
            "config_sha256": config_sha256,
        }

    def outcome_payload(status: str, failure_reason: str = "") -> tuple[dict, ExperimentRecord]:
        timestamp_utc = datetime.now(timezone.utc).isoformat()
        stats = (
            monitor.stats
            if monitor is not None
            else RunStats(0.0, 0.0, 0.0, "cpu")
        )
        completed = status == "completed"
        selected_checkpoint = checkpoint_path if checkpoint_path.is_file() else None
        checkpoint_sha256 = sha256_path(selected_checkpoint) if selected_checkpoint else ""
        best_row = (
            history[best.best_epoch]
            if best.best_epoch is not None and best.best_epoch < len(history)
            else {}
        )
        primary_score = float(best.best_metric) if best.best_metric is not None else 0.0
        per_class_metrics = {
            key.removeprefix("valid_dice_"): float(value)
            for key, value in best_row.items()
            if key.startswith("valid_dice_")
        }
        artifacts = {}
        for name, path in (
            ("effective_config", run_dir / "effective_config.json"),
            ("history", history_path),
            ("checkpoint", checkpoint_path),
            ("best_checkpoint", best_checkpoint_path),
        ):
            if path.is_file():
                artifacts[name] = {
                    "path": str(path.resolve()),
                    "sha256": sha256_path(path),
                }
        summary = {
            "run_id": args.run_id,
            "status": status,
            "timestamp_utc": timestamp_utc,
            "task": "tissue",
            "track": effective_config["track"],
            "model_name": resolved_model["model_name"],
            "encoder_name": resolved_model["encoder_name"],
            "encoder_weights": resolved_model["encoder_weights"],
            "fold": args.fold,
            "heldout_fold": args.fold,
            "protocol_version": PROTOCOL_VERSION,
            "split_id": split_id,
            "score_scope": ScoreScope.FAIR_CV.value,
            "aggregation_method": tissue_evaluator.aggregation_method.value,
            "base_prediction_id": effective_config["base_prediction_id"],
            "seed": args.seed,
            "deterministic": args.deterministic,
            "amp": amp_enabled,
            "gradient_accumulation": args.gradient_accumulation,
            "spatial_mode": args.spatial_mode,
            "crop_policy": args.crop_policy,
            "rare_crop_probability": args.rare_crop_probability,
            "image_size": args.image_size,
            "tile_overlap": args.tile_overlap,
            "config_path": effective_config["config_path"],
            "config_sha256": config_sha256,
            "runtime_seconds": stats.runtime_seconds,
            "peak_cuda_allocated_mb": stats.peak_cuda_allocated_mb,
            "peak_cuda_reserved_mb": stats.peak_cuda_reserved_mb,
            "gpu_name": stats.gpu_name,
            "primary_metric": "valid_mean_foreground_dice",
            "primary_score": primary_score,
            "per_class_metrics": per_class_metrics,
            "artifacts": artifacts,
            "failure_reason": failure_reason,
        }
        record = ExperimentRecord(
            run_id=args.run_id,
            parent_run_id=effective_config["parent_run_id"],
            status=status,
            timestamp_utc=timestamp_utc,
            task="tissue",
            track=effective_config["track"],
            model=resolved_model["model_name"],
            encoder=resolved_model["encoder_name"],
            initialization=initialization,
            fold=args.fold,
            split_id=split_id,
            score_scope=ScoreScope.FAIR_CV.value,
            aggregation_method=tissue_evaluator.aggregation_method.value,
            base_prediction_id=effective_config["base_prediction_id"],
            seed=args.seed,
            config_path=effective_config["config_path"],
            config_sha256=config_sha256,
            checkpoint_path=str(selected_checkpoint.resolve()) if selected_checkpoint else "",
            checkpoint_sha256=checkpoint_sha256,
            predictions_path="",
            predictions_sha256="",
            report_path=str(summary_path.resolve()),
            runtime_seconds=stats.runtime_seconds,
            peak_cuda_allocated_mb=stats.peak_cuda_allocated_mb,
            peak_cuda_reserved_mb=stats.peak_cuda_reserved_mb,
            gpu_name=stats.gpu_name,
            primary_metric="valid_mean_foreground_dice",
            primary_score=primary_score,
            per_class_metrics=per_class_metrics,
            effective_config=effective_config,
            failure_reason=failure_reason,
        )
        if completed and not selected_checkpoint:
            raise RuntimeError("completed run has no checkpoint")
        return summary, record

    def outcome_record_v2(
        legacy_record: ExperimentRecord,
        status: str,
        failure_reason: str = "",
    ) -> ExperimentRecordV2:
        effective_path = run_dir / "effective_config.json"
        all_warnings = list(known_nondeterminism_warnings)
        for warning in observed_nondeterminism_warnings:
            if warning not in all_warnings:
                all_warnings.append(warning)
        return ExperimentRecordV2(
            schema_version=LEDGER_V2_SCHEMA,
            record_id=v2_record_id,
            record_type="training",
            run_id=args.run_id,
            parent_run_id=effective_config["parent_run_id"],
            upstream_record_id="",
            status=status,
            timestamp_utc=legacy_record.timestamp_utc,
            task="tissue",
            track=effective_config["track"],
            model=resolved_model["model_name"],
            encoder=resolved_model["encoder_name"],
            initialization=initialization,
            initialization_source_identity=initialization_source_identity,
            initialization_state_scope=initialization_state_scope,
            initialization_tensor_sha256=initialization_tensor_sha256,
            initialization_source_path=initialization_source_path,
            initialization_source_sha256=initialization_source_sha256,
            seed=args.seed,
            fold=args.fold,
            split_id=split_id,
            score_scope=ScoreScope.FAIR_CV.value,
            aggregation_method=tissue_evaluator.aggregation_method.value,
            base_prediction_id=effective_config["base_prediction_id"],
            evaluator_revision="",
            metric_schema_version="",
            config_path=str(immutable_config_path),
            config_sha256=sha256_path(immutable_config_path),
            effective_config_path=(
                str(effective_path.resolve()) if effective_path.is_file() else ""
            ),
            effective_config_sha256=config_sha256,
            effective_config=effective_config,
            checkpoint_path=legacy_record.checkpoint_path,
            checkpoint_sha256=legacy_record.checkpoint_sha256,
            predictions_path="",
            predictions_sha256="",
            run_summary_path="",
            run_summary_sha256="",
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
            runtime_seconds=legacy_record.runtime_seconds,
            peak_cuda_allocated_mb=legacy_record.peak_cuda_allocated_mb,
            peak_cuda_reserved_mb=legacy_record.peak_cuda_reserved_mb,
            gpu_name=legacy_record.gpu_name,
            primary_metric=legacy_record.primary_metric,
            primary_score=legacy_record.primary_score,
            per_class_metrics=legacy_record.per_class_metrics,
            failure_reason=failure_reason,
        )

    if ledger_v2_path is not None:
        preflight_snapshot_id = canonical_sha256(
            {"record_id": v2_record_id}
        )[:20]
        preflight_snapshot_root = (
            ledger_v2_path.parent
            / "provenance_v2"
            / "runs"
            / preflight_snapshot_id
            / "preflight"
        )
        code_manifest, code_fingerprint = snapshot_path_manifest(
            code_paths, preflight_snapshot_root / "code"
        )
        workspace_manifest, workspace_fingerprint = snapshot_path_manifest(
            workspace_paths, preflight_snapshot_root / "workspace"
        )
        config_entries = [
            entry
            for entry in workspace_manifest["entries"]
            if entry["logical_path"] == "config"
        ]
        if len(config_entries) != 1:
            raise RuntimeError("immutable workspace snapshot has no unique config")
        immutable_config_path = Path(config_entries[0]["path"])

    run_dir = prepare_run_directory(Path(args.run_dir), args.run_id)
    try:
        if ledger_v2_path is not None:
            snapshot_root = run_dir / "provenance_v2"
            run_code_manifest, run_code_fingerprint = snapshot_path_manifest(
                code_paths, snapshot_root / "code"
            )
            run_workspace_manifest, run_workspace_fingerprint = (
                snapshot_path_manifest(
                    workspace_paths, snapshot_root / "workspace"
                )
            )
            config_entries = [
                entry
                for entry in run_workspace_manifest["entries"]
                if entry["logical_path"] == "config"
            ]
            if len(config_entries) != 1:
                raise RuntimeError("immutable workspace snapshot has no unique config")
            code_manifest = run_code_manifest
            code_fingerprint = run_code_fingerprint
            workspace_manifest = run_workspace_manifest
            workspace_fingerprint = run_workspace_fingerprint
            immutable_config_path = Path(config_entries[0]["path"])
        atomic_write_json(run_dir / "effective_config.json", effective_config)
        seed_everything(args.seed, deterministic=args.deterministic)
        warning_stack = ExitStack()
        observed_nondeterminism_warnings = warning_stack.enter_context(
            capture_nondeterminism_warnings()
        )
        loader_generator = make_torch_generator(args.seed)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        amp_enabled = bool(args.amp and device == "cuda")
        monitor = RunMonitor(device)
        with monitor:
            rare_class_ids = parse_class_ids(args.rare_class_ids)
            manifest = load_tissue_manifest(args.manifest)
            train_df = manifest[manifest["fold"] != args.fold]
            valid_df = manifest[manifest["fold"] == args.fold]
            if args.limit_train_samples:
                train_df = train_df.head(args.limit_train_samples).copy()
            if args.limit_valid_samples:
                valid_df = valid_df.head(args.limit_valid_samples).copy()
            if train_df.empty or valid_df.empty:
                raise RuntimeError(
                    f"Fold {args.fold} has empty train/valid split in {args.manifest}"
                )

            model = build_tissue_model(
                args.model, args.encoder, num_classes, args.encoder_weights
            )
            if ledger_v2_path is not None:
                initialization_state, initialization_state_scope = (
                    initialization_state_for_model(model, resolved_model)
                )
                initialization_tensor_sha256 = hash_tensor_state(
                    initialization_state
                )
                (
                    initialization_source_identity,
                    initialization_source_path,
                    initialization_source_sha256,
                ) = initialization_source_evidence(resolved_model, args.seed)
            model = model.to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
            pixel_counts, class_presence = scan_tissue_masks(train_df, num_classes)
            if args.class_weight_power > 0:
                class_weight_values = pixel_class_weights_from_counts(
                    pixel_counts,
                    power=args.class_weight_power,
                    max_weight=args.max_class_weight,
                    background_weight=args.background_weight,
                )
                criterion = torch.nn.CrossEntropyLoss(
                    weight=torch.tensor(
                        class_weight_values, dtype=torch.float32, device=device
                    )
                )
            else:
                criterion = torch.nn.CrossEntropyLoss()

            train_sampler = None
            shuffle_train = True
            if args.rare_sampler == "presence" and rare_class_ids:
                sampler_kwargs = {
                    "weights": sample_weights_from_class_presence(
                        class_presence,
                        rare_class_ids=rare_class_ids,
                        rare_boost=args.rare_sample_boost,
                    ),
                    "num_samples": len(train_df),
                    "replacement": True,
                }
                if "generator" in inspect.signature(WeightedRandomSampler).parameters:
                    sampler_kwargs["generator"] = loader_generator
                train_sampler = WeightedRandomSampler(**sampler_kwargs)
                shuffle_train = False

            loader_kwargs = {
                "num_workers": 0,
                "worker_init_fn": seed_worker,
                "generator": loader_generator,
            }
            train_dataset = TissueDataset(
                train_df,
                args.image_size,
                spatial_mode=args.spatial_mode,
                seed=args.seed + 1009,
                crop_policy=args.crop_policy,
                rare_class_ids=rare_class_ids,
                rare_crop_probability=args.rare_crop_probability,
            )
            valid_dataset = TissueDataset(
                valid_df,
                args.image_size,
                spatial_mode=(
                    "native_full" if args.spatial_mode == "native_crop" else "resize"
                ),
                seed=args.seed + 2003,
            )
            train_loader = DataLoader(
                train_dataset,
                batch_size=args.batch_size,
                shuffle=shuffle_train,
                sampler=train_sampler,
                **loader_kwargs,
            )
            valid_loader = DataLoader(
                valid_dataset,
                batch_size=1,
                shuffle=False,
                **loader_kwargs,
            )
            scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

            print(
                json.dumps(
                    {
                        "run_id": args.run_id,
                        "train_samples": int(len(train_df)),
                        "valid_samples": int(len(valid_df)),
                        "pixel_counts": {
                            TISSUE_ID_TO_NAME[idx]: int(value)
                            for idx, value in enumerate(pixel_counts)
                        },
                        "class_weights": (
                            None
                            if class_weight_values is None
                            else {
                                TISSUE_ID_TO_NAME[idx]: float(value)
                                for idx, value in enumerate(class_weight_values)
                            }
                        ),
                        "rare_class_ids": sorted(rare_class_ids),
                        "rare_sampler": args.rare_sampler,
                        "rare_sample_boost": args.rare_sample_boost,
                        "device": device,
                        "amp": amp_enabled,
                        "gradient_accumulation": args.gradient_accumulation,
                        "spatial_mode": args.spatial_mode,
                        "crop_policy": args.crop_policy,
                        "rare_crop_probability": args.rare_crop_probability,
                        "tile_overlap": args.tile_overlap,
                    },
                    indent=2,
                )
            )

            for epoch in range(args.epochs):
                train_dataset.begin_epoch()
                model.train()
                optimizer.zero_grad(set_to_none=True)
                total = 0.0
                for batch_index, (x, y) in enumerate(train_loader):
                    x, y = x.to(device), y.to(device)
                    with torch.autocast(device_type=device, enabled=amp_enabled):
                        logits = model(x)
                        loss = criterion(logits, y)
                        if args.loss == "dice_ce":
                            loss = loss + multiclass_soft_dice_loss(
                                logits, y, num_classes
                            )
                        scaled_loss = loss / gradient_accumulation_divisor(
                            batch_index,
                            len(train_loader),
                            args.gradient_accumulation,
                        )
                    scaler.scale(scaled_loss).backward()
                    if optimizer_step_due(
                        batch_index, len(train_loader), args.gradient_accumulation
                    ):
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                    total += float(loss.item())

                schedule_hashes = train_dataset.schedule_hashes()

                model.eval()
                valid_loss = 0.0
                intersections = np.zeros(num_classes, dtype=np.float64)
                denominators = np.zeros(num_classes, dtype=np.float64)
                with torch.no_grad():
                    for x, y in valid_loader:
                        x, y = x.to(device), y.to(device)
                        with torch.autocast(device_type=device, enabled=amp_enabled):
                            if args.spatial_mode == "native_crop":
                                logits = tiled_model_logits(
                                    model,
                                    x,
                                    tile_size=args.image_size,
                                    overlap=args.tile_overlap,
                                )
                            else:
                                logits = model(x)
                            loss = criterion(logits, y)
                            if args.loss == "dice_ce":
                                loss = loss + multiclass_soft_dice_loss(
                                    logits, y, num_classes
                                )
                        valid_loss += float(loss.item())
                        pred_np = logits.argmax(dim=1).cpu().numpy()
                        y_np = y.cpu().numpy()
                        for class_id in range(num_classes):
                            pred_mask = pred_np == class_id
                            target_mask = y_np == class_id
                            intersections[class_id] += float(
                                np.logical_and(pred_mask, target_mask).sum()
                            )
                            denominators[class_id] += float(
                                pred_mask.sum() + target_mask.sum()
                            )

                dice_scores = fold_dice_scores(intersections, denominators)
                row = {
                    "epoch": epoch,
                    "train_loss": total / max(len(train_loader), 1),
                    "valid_loss": valid_loss / max(len(valid_loader), 1),
                    "valid_mean_foreground_dice": mean_foreground_dice(dice_scores),
                    **schedule_hashes,
                    "optimizer_steps": int(
                        np.ceil(len(train_loader) / args.gradient_accumulation)
                    ),
                }
                if args.crop_policy == "rare_mixture":
                    row["crop_diagnostics"] = train_dataset.crop_diagnostics()
                for class_id, class_name in TISSUE_ID_TO_NAME.items():
                    row[f"valid_dice_{class_name}"] = dice_scores[class_id]
                history.append(row)
                print(json.dumps(row))
                if best.update(epoch, row["valid_mean_foreground_dice"]):
                    save_checkpoint(best_checkpoint_path, checkpoint_payload())

            save_checkpoint(checkpoint_path, checkpoint_payload())
            atomic_write_json(history_path, history)

        if warning_stack is not None:
            warning_stack.close()
            warning_stack = None
        summary, record = outcome_payload("completed")
        if ledger_v2_path is not None:
            append_dual_experiment_records(
                ledger_path,
                record,
                ledger_v2_path,
                outcome_record_v2(record, "completed"),
                summary_path=summary_path,
                summary=summary,
            )
        else:
            atomic_write_json(summary_path, summary)
            append_experiment_record(ledger_path, record)
    except AccountingPendingError:
        if warning_stack is not None:
            warning_stack.close()
            warning_stack = None
        raise
    except BaseException as exc:
        if warning_stack is not None:
            warning_stack.close()
            warning_stack = None
        failure_reason = repr(exc)
        try:
            summary, record = outcome_payload("failed", failure_reason=failure_reason)
        except Exception as outcome_exc:
            print(
                f"Failed to construct run failure for {args.run_id}: {outcome_exc!r}",
                flush=True,
            )
        else:
            if ledger_v2_path is not None:
                try:
                    append_dual_experiment_records(
                        ledger_path,
                        record,
                        ledger_v2_path,
                        outcome_record_v2(
                            record, "failed", failure_reason=failure_reason
                        ),
                        summary_path=summary_path,
                        summary=summary,
                    )
                except Exception as dual_ledger_exc:
                    raise RuntimeError(
                        f"Failed to publish mandatory dual-ledger failure for "
                        f"{args.run_id}: {dual_ledger_exc!r}"
                    ) from exc
            else:
                try:
                    atomic_write_json(summary_path, summary)
                except Exception as summary_exc:
                    print(
                        f"Failed to write run failure summary for {args.run_id}: "
                        f"{summary_exc!r}",
                        flush=True,
                    )
                try:
                    append_experiment_record(ledger_path, record)
                except Exception as ledger_exc:
                    print(
                        f"Failed to append run failure ledger for {args.run_id}: "
                        f"{ledger_exc!r}",
                        flush=True,
                    )
        raise

    print(f"Wrote {checkpoint_path}")
    if best.best_epoch is not None:
        print(f"Wrote {best_checkpoint_path} from epoch {best.best_epoch}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
