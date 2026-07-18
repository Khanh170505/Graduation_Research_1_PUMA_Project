from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from puma_research.geojson_io import PolygonObject, write_multiple_polygons
from puma_research.labels import get_track_spec
from puma_research.training import extract_local_maxima

try:
    from scripts.train_nuclei import build_classifier
    from scripts.train_nuclei_detector import build_heatmap_unet
except ImportError:
    from train_nuclei import build_classifier
    from train_nuclei_detector import build_heatmap_unet


def square_polygon(x: float, y: float, radius: float) -> list[tuple[float, float]]:
    return [
        (x - radius, y - radius),
        (x + radius, y - radius),
        (x + radius, y + radius),
        (x - radius, y + radius),
    ]


def parse_class_thresholds(text: str, classes: list[str]) -> dict[str, float]:
    if not text.strip():
        return {}
    allowed = set(classes)
    thresholds: dict[str, float] = {}
    for item in text.split(","):
        if not item.strip():
            continue
        if "=" not in item:
            raise ValueError(f"Invalid class threshold '{item}'. Expected label=value.")
        label, value = item.split("=", 1)
        label = label.strip()
        if label not in allowed:
            raise ValueError(f"Unknown class threshold label '{label}'. Expected one of: {', '.join(classes)}")
        threshold = float(value)
        if threshold < 0.0 or threshold > 1.0:
            raise ValueError(f"Class threshold for {label} must be in [0, 1], got {threshold}")
        thresholds[label] = threshold
    return thresholds


def choose_class_with_thresholds(probs, classes: list[str], class_thresholds: dict[str, float], default_threshold: float = 0.0):
    order = probs.argsort(descending=True)
    for class_idx in order.tolist():
        label = classes[int(class_idx)]
        score = float(probs[int(class_idx)])
        if score >= class_thresholds.get(label, default_threshold):
            return int(class_idx), score
    return None


def image_to_detector_tensor(image: Image.Image, image_size: int):
    import torch

    resized = image.resize((image_size, image_size), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def crop_to_tensor(image: Image.Image, x: float, y: float, crop_size: int):
    import torch

    half = crop_size // 2
    cx = int(round(x))
    cy = int(round(y))
    crop = image.crop((cx - half, cy - half, cx + half, cy + half)).resize((crop_size, crop_size), Image.Resampling.BILINEAR)
    arr = np.asarray(crop, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return torch.from_numpy(arr)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict PUMA nuclei instances using heatmap detector + crop classifier.")
    parser.add_argument("--detector-checkpoint", required=True)
    parser.add_argument("--classifier-checkpoint", required=True)
    parser.add_argument("--manifest", default="data/processed/folds.csv")
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--track", type=int, choices=[1, 2], required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--image-size", type=int, default=0, help="0 means use detector checkpoint image_size.")
    parser.add_argument("--crop-size", type=int, default=0, help="0 means use classifier checkpoint crop_size, falling back to 64.")
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--min-distance", type=int, default=6)
    parser.add_argument("--polygon-radius", type=float, default=6.0)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--min-class-score", type=float, default=0.0)
    parser.add_argument(
        "--class-thresholds",
        default="",
        help="Optional comma-separated class thresholds, e.g. nuclei_other=0.55,nuclei_tumor=0.10. Falls back to the next class if the top class is below its threshold.",
    )
    parser.add_argument("--limit", type=int, default=0, help="Optional debug limit on validation samples.")
    args = parser.parse_args()

    import torch

    spec = get_track_spec(args.track)
    manifest = pd.read_csv(args.manifest)
    valid = manifest[manifest["fold"] == args.fold].copy()
    if args.limit:
        valid = valid.head(args.limit)
    if valid.empty:
        raise SystemExit(f"No validation samples found for fold {args.fold}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    detector_checkpoint = torch.load(args.detector_checkpoint, map_location=device)
    detector_image_size = args.image_size or int(detector_checkpoint.get("image_size", 256))
    detector = build_heatmap_unet().to(device)
    detector.load_state_dict(detector_checkpoint["model"])
    detector.eval()

    classifier_checkpoint = torch.load(args.classifier_checkpoint, map_location=device)
    classes = classifier_checkpoint.get("classes", spec.nuclei_classes)
    class_thresholds = parse_class_thresholds(args.class_thresholds, classes)
    crop_size = args.crop_size or int(classifier_checkpoint.get("crop_size", 64))
    classifier = build_classifier(len(classes)).to(device)
    classifier.load_state_dict(classifier_checkpoint["model"])
    classifier.eval()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for row in valid.itertuples(index=False):
            image = Image.open(row.image).convert("RGB")
            width, height = image.size
            x = image_to_detector_tensor(image, detector_image_size).to(device)
            heatmap = torch.sigmoid(detector(x)).squeeze(0).squeeze(0).cpu().numpy()
            peaks = extract_local_maxima(heatmap, threshold=args.threshold, min_distance=args.min_distance)

            objects: list[PolygonObject] = []
            if peaks:
                crops = []
                centers: list[tuple[float, float, float]] = []
                sx = width / float(detector_image_size)
                sy = height / float(detector_image_size)
                for peak_x, peak_y, detector_score in peaks:
                    cx = peak_x * sx
                    cy = peak_y * sy
                    crops.append(crop_to_tensor(image, cx, cy, crop_size))
                    centers.append((cx, cy, detector_score))

                for start in range(0, len(crops), args.batch_size):
                    batch = torch.stack(crops[start : start + args.batch_size]).to(device)
                    probs = torch.softmax(classifier(batch), dim=1)
                    for offset, sample_probs in zip(range(start, min(start + args.batch_size, len(crops))), probs.cpu()):
                        selected = choose_class_with_thresholds(sample_probs, classes, class_thresholds, default_threshold=args.min_class_score)
                        if selected is None:
                            continue
                        class_idx, class_score = selected
                        cx, cy, detector_score = centers[offset]
                        label = classes[int(class_idx)]
                        score = float(detector_score) * float(class_score)
                        objects.append(
                            PolygonObject(
                                label=label,
                                points=square_polygon(cx, cy, args.polygon_radius),
                                score=score,
                            )
                        )

            out_path = output_dir / f"{row.sample_id}_nuclei.json"
            write_multiple_polygons(out_path, objects)
            print(f"{out_path} detections={len(objects)}")
            image.close()


if __name__ == "__main__":
    main()
