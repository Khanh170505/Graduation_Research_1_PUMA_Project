from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import torch
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from PIL import Image


def to_puma_labels(label: np.ndarray) -> np.ndarray:
    """Map the official nnU-Net class order to this repository's PUMA IDs."""
    result = np.asarray(label, dtype=np.uint8).copy()
    mapping = {1: 3, 2: 1, 3: 4, 4: 2, 5: 5}
    for source, target in mapping.items():
        result[label == source] = target
    return result.squeeze()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the official PUMA nnU-Net tissue model on one validation fold.")
    parser.add_argument("--manifest", default="data/processed/tissue_masks/manifest_with_masks.csv")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--checkpoint-name", default="checkpoint_best.pth")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest)
    if "fold" not in manifest.columns:
        folds = pd.read_csv("data/processed/folds.csv")[["sample_id", "fold"]]
        manifest = manifest.merge(folds, on="sample_id", how="left")
    frame = manifest[manifest["fold"] == args.fold].reset_index(drop=True)
    if args.limit > 0:
        frame = frame.head(args.limit)
    if frame.empty:
        raise SystemExit(f"No samples found for fold {args.fold}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    predictor = nnUNetPredictor(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=True,
        device=device,
        verbose=False,
        verbose_preprocessing=False,
        allow_tqdm=False,
    )
    predictor.initialize_from_trained_model_folder(
        args.model_dir,
        use_folds=None,
        checkpoint_name=args.checkpoint_name,
    )

    started = time.perf_counter()
    samples = []
    for row in frame.itertuples(index=False):
        sample_started = time.perf_counter()
        image = np.asarray(Image.open(row.image).convert("RGB"), dtype=np.uint8)
        input_image = np.transpose(image[None, ...], (3, 0, 1, 2))
        properties = {"spacing": [1, 1, 1], "size": [[image.shape[1], image.shape[0]]]}
        prediction = predictor.predict_single_npy_array(
            input_image=input_image,
            image_properties=properties,
            output_file_truncated=None,
            save_or_return_probabilities=False,
        )
        label = to_puma_labels(prediction)
        output_path = output_dir / f"{row.sample_id}_tissue_mask.tif"
        tifffile.imwrite(output_path, label, resolution=(300, 300))
        elapsed = time.perf_counter() - sample_started
        samples.append({"sample_id": row.sample_id, "seconds": elapsed})
        print(json.dumps(samples[-1]))

    summary = {
        "fold": args.fold,
        "samples": len(samples),
        "device": str(device),
        "elapsed_seconds": time.perf_counter() - started,
        "per_sample": samples,
    }
    (output_dir / "runtime.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "per_sample"}, indent=2))


if __name__ == "__main__":
    main()
