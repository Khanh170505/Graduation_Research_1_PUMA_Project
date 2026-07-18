from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from puma_research.geojson_io import read_geojson
from puma_research.instance_export import (
    load_tissue_mask,
    normalized_entropy,
    sample_tissue_id_at_xy,
    sample_tissue_posterior_at_xy,
)
from puma_research.labels import TISSUE_ID_TO_NAME, collapse_track2_label, get_track_spec
from puma_research.training import extract_local_maxima

try:
    from scripts.predict_nuclei_detector import crop_to_tensor, image_to_detector_tensor
    from scripts.train_nuclei import build_classifier
    from scripts.train_nuclei_detector import build_heatmap_unet
except ModuleNotFoundError:  # Direct execution adds scripts/ instead of repo root.
    from predict_nuclei_detector import crop_to_tensor, image_to_detector_tensor
    from train_nuclei import build_classifier
    from train_nuclei_detector import build_heatmap_unet


def tissue_mask_path(tissue_dir: str | Path, sample_id: str) -> Path:
    return Path(tissue_dir) / f"{sample_id}_tissue_mask.tif"


def tissue_posterior_path(tissue_dir: str | Path, sample_id: str) -> Path:
    return Path(tissue_dir) / f"{sample_id}_tissue_posterior.npz"


def load_tissue_posterior(path: str | Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as archive:
        if "posterior" not in archive:
            raise ValueError(f"Missing posterior array in {path}")
        posterior = np.asarray(archive["posterior"])
    if posterior.ndim != 3 or posterior.shape[2] != len(TISSUE_ID_TO_NAME):
        raise ValueError(
            f"Tissue posterior must be HxWx{len(TISSUE_ID_TO_NAME)}, "
            f"found {posterior.shape}"
        )
    if not np.isfinite(posterior).all() or np.any(posterior < 0):
        raise ValueError("Tissue posterior must contain finite non-negative values")
    return posterior


def sample_tissue(mask: np.ndarray | None, x: float, y: float) -> int:
    if mask is None:
        return 0
    return sample_tissue_id_at_xy(mask, x, y)


def add_tissue_context(
    record: dict[str, object],
    *,
    mask: np.ndarray | None,
    posterior: np.ndarray | None,
    x: float,
    y: float,
) -> None:
    sampled_posterior = None
    if posterior is not None:
        sampled_posterior = sample_tissue_posterior_at_xy(posterior, x, y)
    if mask is not None:
        tissue_label = sample_tissue(mask, x, y)
    elif sampled_posterior is not None:
        tissue_label = int(np.argmax(sampled_posterior))
    else:
        tissue_label = 0
    record["tissue_label"] = tissue_label
    if sampled_posterior is not None:
        record["tissue_entropy"] = normalized_entropy(sampled_posterior)
        record["tissue_confidence"] = float(sampled_posterior.max())
        for class_id, class_name in TISSUE_ID_TO_NAME.items():
            record[f"tissue_prob_{class_name}"] = float(sampled_posterior[class_id])


def export_gt_instances(args: argparse.Namespace, manifest: pd.DataFrame, classes: list[str]) -> pd.DataFrame:
    rows = []
    tissue_dir = Path(args.tissue_dir) if args.tissue_dir else None
    posterior_dir = (
        Path(args.tissue_posterior_dir) if args.tissue_posterior_dir else None
    )
    for row in manifest.itertuples(index=False):
        mask = load_tissue_mask(tissue_mask_path(tissue_dir, row.sample_id)) if tissue_dir else None
        posterior = (
            load_tissue_posterior(tissue_posterior_path(posterior_dir, row.sample_id))
            if posterior_dir
            else None
        )
        for obj in read_geojson(row.nuclei_geojson):
            x, y = obj.centroid
            label = collapse_track2_label(obj.label, args.track)
            if label not in classes:
                continue
            record: dict[str, object] = {
                "sample_id": row.sample_id,
                "fold": int(row.fold),
                "image": row.image,
                "x": float(x),
                "y": float(y),
                "gt_class": label,
            }
            add_tissue_context(record, mask=mask, posterior=posterior, x=x, y=y)
            rows.append(record)
    return pd.DataFrame(rows)


def export_pred_instances(args: argparse.Namespace, manifest: pd.DataFrame, classes: list[str]) -> pd.DataFrame:
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    detector_checkpoint = torch.load(args.detector_checkpoint, map_location=device)
    detector_image_size = args.image_size or int(detector_checkpoint.get("image_size", 256))
    detector = build_heatmap_unet().to(device)
    detector.load_state_dict(detector_checkpoint["model"])
    detector.eval()

    classifier_checkpoint = torch.load(args.classifier_checkpoint, map_location=device)
    classifier_classes = list(classifier_checkpoint.get("classes", classes))
    if classifier_classes != classes:
        raise ValueError(f"Classifier classes {classifier_classes} do not match expected track classes {classes}")
    crop_size = args.crop_size or int(classifier_checkpoint.get("crop_size", 64))
    classifier = build_classifier(len(classes)).to(device)
    classifier.load_state_dict(classifier_checkpoint["model"])
    classifier.eval()

    rows = []
    tissue_dir = Path(args.tissue_dir) if args.tissue_dir else None
    posterior_dir = (
        Path(args.tissue_posterior_dir) if args.tissue_posterior_dir else None
    )
    with torch.no_grad():
        for row in manifest.itertuples(index=False):
            image = Image.open(row.image).convert("RGB")
            width, height = image.size
            mask = load_tissue_mask(tissue_mask_path(tissue_dir, row.sample_id), size=(width, height)) if tissue_dir else None
            posterior = (
                load_tissue_posterior(
                    tissue_posterior_path(posterior_dir, row.sample_id)
                )
                if posterior_dir
                else None
            )
            x = image_to_detector_tensor(image, detector_image_size).to(device)
            heatmap = torch.sigmoid(detector(x)).squeeze(0).squeeze(0).cpu().numpy()
            peaks = extract_local_maxima(heatmap, threshold=args.threshold, min_distance=args.min_distance)
            if not peaks:
                image.close()
                continue

            crops = []
            centers = []
            sx = width / float(detector_image_size)
            sy = height / float(detector_image_size)
            for peak_x, peak_y, detector_score in peaks:
                cx = float(peak_x * sx)
                cy = float(peak_y * sy)
                crops.append(crop_to_tensor(image, cx, cy, crop_size))
                centers.append((cx, cy, float(detector_score)))

            for start in range(0, len(crops), args.batch_size):
                batch = torch.stack(crops[start : start + args.batch_size]).to(device)
                probs = torch.softmax(classifier(batch), dim=1).cpu().numpy()
                for offset, prob in zip(range(start, min(start + args.batch_size, len(crops))), probs):
                    cx, cy, detector_score = centers[offset]
                    class_idx = int(np.argmax(prob))
                    record: dict[str, object] = {
                        "sample_id": row.sample_id,
                        "fold": int(row.fold),
                        "image": row.image,
                        "x": cx,
                        "y": cy,
                        "detector_score": detector_score,
                        "pred_class": classes[class_idx],
                        "pred_score": float(prob[class_idx]),
                        "score": float(detector_score * prob[class_idx]),
                    }
                    add_tissue_context(
                        record,
                        mask=mask,
                        posterior=posterior,
                        x=cx,
                        y=cy,
                    )
                    for cls, value in zip(classes, prob):
                        record[f"prob_{cls}"] = float(value)
                    rows.append(record)
            image.close()
            print(f"{row.sample_id}: exported {len(peaks)} instances")
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export PUMA nuclei instances to CSV for tissue-aware refinement.")
    parser.add_argument("--mode", choices=["gt", "pred"], required=True)
    parser.add_argument("--manifest", default="data/processed/folds.csv")
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--split", choices=["train", "valid", "all"], default="valid")
    parser.add_argument("--track", type=int, choices=[1, 2], required=True)
    parser.add_argument("--tissue-dir", default="", help="Directory containing <sample_id>_tissue_mask.tif for tissue context.")
    parser.add_argument(
        "--tissue-posterior-dir",
        default="",
        help="Directory containing OOF <sample_id>_tissue_posterior.npz files.",
    )
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--detector-checkpoint", default="")
    parser.add_argument("--classifier-checkpoint", default="")
    parser.add_argument("--image-size", type=int, default=0)
    parser.add_argument("--crop-size", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.65)
    parser.add_argument("--min-distance", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    spec = get_track_spec(args.track)
    manifest = pd.read_csv(args.manifest)
    if args.split == "train":
        selected = manifest[manifest["fold"] != args.fold].copy()
    elif args.split == "valid":
        selected = manifest[manifest["fold"] == args.fold].copy()
    else:
        selected = manifest.copy()
    if args.limit:
        selected = selected.head(args.limit)
    if selected.empty:
        raise SystemExit(f"No rows selected for split={args.split}, fold={args.fold}")

    if args.mode == "pred" and (not args.detector_checkpoint or not args.classifier_checkpoint):
        raise SystemExit("--detector-checkpoint and --classifier-checkpoint are required for --mode pred")

    if args.mode == "gt":
        frame = export_gt_instances(args, selected, spec.nuclei_classes)
    else:
        frame = export_pred_instances(args, selected, spec.nuclei_classes)

    output = Path(args.output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    print(f"Wrote {output} with {len(frame)} instances")


if __name__ == "__main__":
    main()
