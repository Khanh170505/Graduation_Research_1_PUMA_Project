from __future__ import annotations

import argparse
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from puma_research.provenance import atomic_write_json, canonical_sha256, sha256_path
from puma_research.protocol_registry import (
    PROTOCOL_VERSION,
    ProtocolError,
    get_evaluator_spec,
    resolve_trusted_heldout_fold,
    split_id_for_fold,
    validate_fold,
)
from puma_research.reproducibility import RunMonitor
from puma_research.tissue_posterior import (
    TISSUE_POSTERIOR_CONTENT_TYPE,
    TISSUE_POSTERIOR_SCHEMA,
    validate_tissue_posterior_artifact,
)
from puma_research.tissue_spatial import tiled_model_logits

try:
    from scripts.train_tissue import build_tiny_unet, build_tissue_model, load_tissue_manifest
except ModuleNotFoundError:  # Direct script execution adds scripts/ rather than the repo root.
    from train_tissue import build_tiny_unet, build_tissue_model, load_tissue_manifest


def prepare_prediction_directory(output_dir: Path) -> Path:
    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing prediction directory: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=False)
    return output_dir


def resolve_prediction_directories(
    output_dir: str | Path,
    *,
    save_posterior: bool,
    posterior_output_dir: str | Path | None,
) -> tuple[Path, Path | None]:
    masks = Path(output_dir)
    posterior = (
        Path(posterior_output_dir)
        if posterior_output_dir is not None and str(posterior_output_dir).strip()
        else None
    )
    if save_posterior and posterior is None:
        raise ValueError("--save-posterior requires --posterior-output-dir")
    if not save_posterior and posterior is not None:
        raise ValueError("--posterior-output-dir requires --save-posterior")
    if posterior is not None and masks.resolve() == posterior.resolve():
        raise ValueError("mask and posterior output directories must differ")
    return masks, posterior


def load_trusted_checkpoint(checkpoint_path: Path) -> object:
    import torch

    load_kwargs: dict[str, object] = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        load_kwargs["weights_only"] = True
    return torch.load(checkpoint_path, **load_kwargs)


def validate_checkpoint_effective_config(checkpoint: dict) -> str:
    if not isinstance(checkpoint, dict):
        raise ValueError("checkpoint payload must be a mapping")

    for field in (
        "run_id",
        "model_name",
        "encoder_name",
        "encoder_weights",
        "config_sha256",
    ):
        value = checkpoint.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"checkpoint {field} must be a non-empty string")
    if not isinstance(checkpoint.get("model"), dict):
        raise ValueError("checkpoint model must be a state mapping")
    for field in ("num_classes", "image_size"):
        value = checkpoint.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"checkpoint {field} must be a positive integer")

    effective_config = checkpoint.get("effective_config")
    if not isinstance(effective_config, dict):
        raise ValueError("checkpoint is missing effective_config")
    resolved_model = effective_config.get("resolved_model")
    if not isinstance(resolved_model, dict):
        raise ValueError("checkpoint effective_config is missing resolved_model")
    for field in ("model_name", "encoder_name", "encoder_weights"):
        value = resolved_model.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"checkpoint effective_config resolved_model is missing {field}"
            )

    config_sha256 = canonical_sha256(effective_config)
    if checkpoint["config_sha256"] != config_sha256:
        raise ValueError("checkpoint config_sha256 conflicts with effective_config")

    expected_values = {
        "model_name": resolved_model["model_name"],
        "encoder_name": resolved_model["encoder_name"],
        "encoder_weights": resolved_model["encoder_weights"],
        "num_classes": effective_config.get("num_classes"),
    }
    for field, expected in expected_values.items():
        if expected is None:
            raise ValueError(f"checkpoint effective_config is missing {field}")
        if checkpoint.get(field) != expected:
            raise ValueError(
                f"checkpoint {field} conflicts with effective_config: "
                f"{checkpoint.get(field)!r} != {expected!r}"
            )

    return config_sha256


def image_to_tensor(
    image_path: str,
    image_size: int,
    spatial_mode: str = "resize",
):
    import torch

    image = Image.open(image_path).convert("RGB")
    original_size = image.size
    if spatial_mode == "resize":
        image = image.resize((image_size, image_size), Image.Resampling.BILINEAR)
    elif spatial_mode != "native_crop":
        raise ValueError(f"unsupported spatial_mode: {spatial_mode}")
    arr = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return torch.from_numpy(arr).unsqueeze(0), original_size


def posterior_from_logits(logits, original_size: tuple[int, int]) -> np.ndarray:
    import torch
    import torch.nn.functional as F

    if logits.ndim != 4 or logits.shape[0] != 1:
        raise ValueError("tissue logits must have shape 1xCxHxW")
    width, height = original_size
    if width < 1 or height < 1:
        raise ValueError("original_size must be positive")
    resized_logits = F.interpolate(
        logits.float(), size=(height, width), mode="bilinear", align_corners=False
    )
    posterior = torch.softmax(resized_logits, dim=1)
    return (
        posterior.squeeze(0)
        .permute(1, 2, 0)
        .cpu()
        .numpy()
        .astype(np.float16)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict PUMA tissue masks for one validation fold.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", default="data/processed/tissue_masks/manifest_with_masks.csv")
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--image-size", type=int, default=0, help="0 means use image_size stored in checkpoint, falling back to 256.")
    parser.add_argument(
        "--save-posterior",
        action="store_true",
        help="Save compressed float16 HxWxC tissue posterior arrays for OOF consumers.",
    )
    parser.add_argument(
        "--posterior-output-dir",
        default="",
        help="Exclusive directory for posterior NPZ files; required with --save-posterior.",
    )
    args = parser.parse_args()

    import torch

    checkpoint_path = Path(args.checkpoint)
    checkpoint = load_trusted_checkpoint(checkpoint_path)
    try:
        config_sha256 = validate_checkpoint_effective_config(checkpoint)
        requested_fold = validate_fold(args.fold, "requested_fold")
        checkpoint_heldout_fold = resolve_trusted_heldout_fold(checkpoint)
        if requested_fold != checkpoint_heldout_fold:
            raise ProtocolError(
                f"requested fold {requested_fold} does not match checkpoint "
                f"heldout fold {checkpoint_heldout_fold}"
            )
    except (ProtocolError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    manifest = load_tissue_manifest(args.manifest)
    valid = manifest[manifest["fold"] == requested_fold].copy()
    if valid.empty:
        raise SystemExit(f"No validation samples found for fold {requested_fold}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    image_size = args.image_size or checkpoint["image_size"]
    spatial_mode = checkpoint.get("spatial_mode", "resize")
    tile_overlap = checkpoint.get("tile_overlap", 128)
    if spatial_mode not in {"resize", "native_crop"}:
        raise SystemExit(f"Unsupported checkpoint spatial_mode: {spatial_mode}")
    if spatial_mode == "native_crop" and (
        isinstance(tile_overlap, bool)
        or not isinstance(tile_overlap, int)
        or tile_overlap < 0
        or tile_overlap >= image_size
    ):
        raise SystemExit("Checkpoint tile_overlap must satisfy 0 <= overlap < image_size")
    model = build_tissue_model(
        model_name=checkpoint["model_name"],
        encoder_name=checkpoint["encoder_name"],
        encoder_weights=checkpoint["encoder_weights"],
        num_classes=checkpoint["num_classes"],
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    try:
        output_dir, posterior_output_dir = resolve_prediction_directories(
            args.output_dir,
            save_posterior=bool(args.save_posterior),
            posterior_output_dir=args.posterior_output_dir,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    try:
        if posterior_output_dir is not None and posterior_output_dir.exists():
            raise FileExistsError(
                "Refusing to overwrite existing posterior directory: "
                f"{posterior_output_dir}"
            )
        prepare_prediction_directory(output_dir)
        if posterior_output_dir is not None:
            prepare_prediction_directory(posterior_output_dir)
    except FileExistsError as exc:
        raise SystemExit(str(exc)) from exc

    predicted_sample_ids: list[str] = []
    posterior_files: dict[str, dict[str, object]] = {}
    with RunMonitor(device) as monitor:
        with torch.no_grad():
            for row in valid.itertuples(index=False):
                x, original_size = image_to_tensor(
                    row.image, image_size, spatial_mode=spatial_mode
                )
                x = x.to(device)
                if spatial_mode == "native_crop":
                    logits = tiled_model_logits(
                        model,
                        x,
                        tile_size=image_size,
                        overlap=tile_overlap,
                    )
                else:
                    logits = model(x)
                pred = logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
                mask = Image.fromarray(pred).resize(
                    original_size, Image.Resampling.NEAREST
                )
                out_path = output_dir / f"{row.sample_id}_tissue_mask.tif"
                mask.save(out_path)
                if args.save_posterior:
                    assert posterior_output_dir is not None
                    posterior = posterior_from_logits(logits, original_size)
                    posterior_path = (
                        posterior_output_dir
                        / f"{row.sample_id}_tissue_posterior.npz"
                    )
                    np.savez_compressed(
                        posterior_path,
                        posterior=posterior,
                    )
                    posterior_files[str(row.sample_id)] = {
                        "path": str(posterior_path.resolve()),
                        "sha256": sha256_path(posterior_path),
                        "shape": list(posterior.shape),
                        "dtype": str(posterior.dtype),
                    }
                predicted_sample_ids.append(str(row.sample_id))
                print(out_path)

    metadata = {
        "task": "tissue",
        "track": 1,
        "class_order": list(get_evaluator_spec("tissue").class_order),
        "prediction_schema_version": "puma_tissue_prediction_v1",
        "content_type": "tissue_mask_directory",
        "posterior_artifact_separate": bool(args.save_posterior),
        "checkpoint_path": str(checkpoint_path.resolve()),
        "checkpoint_sha256": sha256_path(checkpoint_path),
        "checkpoint_run_id": checkpoint["run_id"],
        "config_sha256": config_sha256,
        "protocol_version": PROTOCOL_VERSION,
        "split_id": split_id_for_fold(requested_fold),
        "checkpoint_heldout_fold": checkpoint_heldout_fold,
        "requested_fold": requested_fold,
        "fold": requested_fold,
        "training_folds": sorted(set(range(5)) - {requested_fold}),
        "producer_record_id": checkpoint.get(
            "training_record_id", f"{checkpoint['run_id']}:training"
        ),
        "image_size": image_size,
        "spatial_mode": spatial_mode,
        "tile_overlap": tile_overlap,
        "device": device,
        "runtime_seconds": monitor.stats.runtime_seconds,
        "peak_cuda_allocated_mb": monitor.stats.peak_cuda_allocated_mb,
        "peak_cuda_reserved_mb": monitor.stats.peak_cuda_reserved_mb,
        "gpu_name": monitor.stats.gpu_name,
        "predicted_sample_ids": sorted(predicted_sample_ids),
    }
    mask_metadata_path = output_dir / "prediction_metadata.json"
    atomic_write_json(mask_metadata_path, metadata)
    print(mask_metadata_path)
    if args.save_posterior:
        assert posterior_output_dir is not None
        posterior_metadata = {
            "schema_version": TISSUE_POSTERIOR_SCHEMA,
            "content_type": TISSUE_POSTERIOR_CONTENT_TYPE,
            "task": "tissue",
            "track": 1,
            "class_order": list(get_evaluator_spec("tissue").class_order),
            "dtype": "float16",
            "layout": "HWC",
            "checkpoint_path": str(checkpoint_path.resolve()),
            "checkpoint_sha256": sha256_path(checkpoint_path),
            "checkpoint_run_id": checkpoint["run_id"],
            "config_sha256": config_sha256,
            "protocol_version": PROTOCOL_VERSION,
            "fold": requested_fold,
            "split_id": split_id_for_fold(requested_fold),
            "training_folds": sorted(set(range(5)) - {requested_fold}),
            "producer_record_id": checkpoint.get(
                "training_record_id", f"{checkpoint['run_id']}:training"
            ),
            "predicted_sample_ids": sorted(predicted_sample_ids),
            "mask_prediction_metadata_path": str(mask_metadata_path.resolve()),
            "mask_prediction_metadata_sha256": sha256_path(mask_metadata_path),
            "files": posterior_files,
            "runtime_seconds": monitor.stats.runtime_seconds,
            "peak_cuda_allocated_mb": monitor.stats.peak_cuda_allocated_mb,
            "peak_cuda_reserved_mb": monitor.stats.peak_cuda_reserved_mb,
            "gpu_name": monitor.stats.gpu_name,
        }
        posterior_metadata_path = posterior_output_dir / "posterior_metadata.json"
        atomic_write_json(posterior_metadata_path, posterior_metadata)
        validate_tissue_posterior_artifact(
            posterior_output_dir,
            expected_sample_ids=predicted_sample_ids,
            checkpoint_path=checkpoint_path,
            checkpoint_sha256=sha256_path(checkpoint_path),
            config_sha256=config_sha256,
            fold=requested_fold,
            mask_prediction_metadata_path=mask_metadata_path,
        )
        print(posterior_metadata_path)


if __name__ == "__main__":
    main()
