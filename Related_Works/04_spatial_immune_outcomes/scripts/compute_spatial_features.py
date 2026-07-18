from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


NUCLEI_CLASSES = ["nuclei_tumor", "nuclei_lymphocyte", "nuclei_other"]
TISSUE_CLASSES = {
    0: "background",
    1: "stroma",
    2: "blood_vessel",
    3: "tumor",
    4: "epidermis",
    5: "necrosis",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compute spatial immune features from PUMA nuclei/tissue predictions.")
    parser.add_argument("--nuclei-dir", required=True, help="Directory with *_nuclei.json or melanoma-3-class-nuclei-segmentation.json.")
    parser.add_argument("--tissue-dir", required=True, help="Directory with tissue masks, recursively searched.")
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--pixel-size-um", type=float, default=0.25)
    parser.add_argument("--near-radii-um", default="20,50,100")
    return parser


def read_multiple_polygons(path: Path) -> list[dict[str, object]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for item in payload.get("polygons", []):
        points = item.get("path_points", [])
        if len(points) < 3:
            continue
        arr = np.asarray([[float(p[0]), float(p[1])] for p in points], dtype=np.float64)
        rows.append(
            {
                "label": str(item.get("name", "")),
                "score": float(item.get("score", 1.0)),
                "x": float(arr[:, 0].mean()),
                "y": float(arr[:, 1].mean()),
            }
        )
    return rows


def sample_id_from_nuclei_json(path: Path) -> str:
    name = path.stem
    if name == "melanoma-3-class-nuclei-segmentation":
        return "single_case"
    if name.endswith("_nuclei"):
        return name[: -len("_nuclei")]
    return name


def find_nuclei_files(root: Path) -> list[Path]:
    files = sorted(root.rglob("*_nuclei.json"))
    official = sorted(root.rglob("melanoma-3-class-nuclei-segmentation.json"))
    return files + official


def find_tissue_mask(tissue_root: Path, sample_id: str) -> Path | None:
    candidates = [
        tissue_root / f"{sample_id}_tissue_mask.tif",
        tissue_root / f"{sample_id}.tif",
        tissue_root / "images" / "melanoma-tissue-mask-segmentation" / f"{sample_id}.tif",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    recursive = list(tissue_root.rglob(f"{sample_id}*.tif"))
    if recursive:
        return sorted(recursive)[0]
    all_tifs = sorted(tissue_root.rglob("*.tif"))
    if sample_id == "single_case" and len(all_tifs) == 1:
        return all_tifs[0]
    return None


def load_tissue(path: Path | None) -> np.ndarray | None:
    if path is None:
        return None
    with Image.open(path) as image:
        return np.asarray(image, dtype=np.uint8)


def tissue_at(mask: np.ndarray | None, x: float, y: float) -> int:
    if mask is None:
        return -1
    px = int(round(x))
    py = int(round(y))
    if px < 0 or py < 0 or py >= mask.shape[0] or px >= mask.shape[1]:
        return -1
    return int(mask[py, px])


def nearest_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.asarray([], dtype=np.float64)
    try:
        from scipy.spatial import cKDTree

        tree = cKDTree(b)
        dist, _ = tree.query(a, k=1)
        return np.asarray(dist, dtype=np.float64)
    except Exception:
        out = []
        for point in a:
            out.append(float(np.linalg.norm(b - point[None, :], axis=1).min()))
        return np.asarray(out, dtype=np.float64)


def safe_mean(values: np.ndarray) -> float:
    return float(values.mean()) if len(values) else math.nan


def safe_median(values: np.ndarray) -> float:
    return float(np.median(values)) if len(values) else math.nan


def compute_features(nuclei_path: Path, tissue_root: Path, pixel_size_um: float, near_radii_um: list[float]) -> dict[str, object]:
    sample_id = sample_id_from_nuclei_json(nuclei_path)
    nuclei = read_multiple_polygons(nuclei_path)
    tissue_path = find_tissue_mask(tissue_root, sample_id)
    tissue = load_tissue(tissue_path)

    labels = [str(row["label"]) for row in nuclei]
    counts = Counter(labels)
    xy_by_class = {
        cls: np.asarray([(float(row["x"]), float(row["y"])) for row in nuclei if row["label"] == cls], dtype=np.float64)
        for cls in NUCLEI_CLASSES
    }
    tumor_xy = xy_by_class["nuclei_tumor"]
    lymph_xy = xy_by_class["nuclei_lymphocyte"]
    lymph_to_tumor_px = nearest_distances(lymph_xy, tumor_xy)
    tumor_to_lymph_px = nearest_distances(tumor_xy, lymph_xy)

    row: dict[str, object] = {
        "sample_id": sample_id,
        "nuclei_file": str(nuclei_path),
        "tissue_file": "" if tissue_path is None else str(tissue_path),
        "n_total": len(nuclei),
    }
    for cls in NUCLEI_CLASSES:
        row[f"n_{cls}"] = int(counts.get(cls, 0))
    row["lymphocyte_tumor_ratio"] = float(counts.get("nuclei_lymphocyte", 0) / max(counts.get("nuclei_tumor", 0), 1))

    if tissue is not None:
        values, value_counts = np.unique(tissue, return_counts=True)
        tissue_counts = {int(k): int(v) for k, v in zip(values, value_counts)}
        for tissue_id, tissue_name in TISSUE_CLASSES.items():
            row[f"area_px_{tissue_name}"] = int(tissue_counts.get(tissue_id, 0))
        tumor_area_px = max(int(tissue_counts.get(3, 0)), 1)
        row["tumor_area_mm2"] = float(tumor_area_px * (pixel_size_um**2) / 1_000_000.0)
        row["lymphocytes_per_tumor_mm2"] = float(counts.get("nuclei_lymphocyte", 0) / max(row["tumor_area_mm2"], 1e-9))

        tissue_labels = [tissue_at(tissue, float(n["x"]), float(n["y"])) for n in nuclei]
        lymph_tissue = [t for t, n in zip(tissue_labels, nuclei) if n["label"] == "nuclei_lymphocyte"]
        row["intratumoral_lymphocyte_fraction"] = float(sum(1 for t in lymph_tissue if t == 3) / max(len(lymph_tissue), 1))
        row["stromal_lymphocyte_fraction"] = float(sum(1 for t in lymph_tissue if t == 1) / max(len(lymph_tissue), 1))
    else:
        for tissue_name in TISSUE_CLASSES.values():
            row[f"area_px_{tissue_name}"] = math.nan
        row["tumor_area_mm2"] = math.nan
        row["lymphocytes_per_tumor_mm2"] = math.nan
        row["intratumoral_lymphocyte_fraction"] = math.nan
        row["stromal_lymphocyte_fraction"] = math.nan

    row["mean_lymphocyte_to_tumor_um"] = safe_mean(lymph_to_tumor_px) * pixel_size_um
    row["median_lymphocyte_to_tumor_um"] = safe_median(lymph_to_tumor_px) * pixel_size_um
    row["mean_tumor_to_lymphocyte_um"] = safe_mean(tumor_to_lymph_px) * pixel_size_um
    for radius_um in near_radii_um:
        radius_px = radius_um / max(pixel_size_um, 1e-9)
        row[f"lymphocytes_within_{int(radius_um)}um_tumor_fraction"] = float((lymph_to_tumor_px <= radius_px).mean()) if len(lymph_to_tumor_px) else math.nan
    return row


def main() -> None:
    args = build_parser().parse_args()
    nuclei_root = Path(args.nuclei_dir)
    tissue_root = Path(args.tissue_dir)
    near_radii_um = [float(x.strip()) for x in args.near_radii_um.split(",") if x.strip()]
    files = find_nuclei_files(nuclei_root)
    if not files:
        raise SystemExit(f"No nuclei JSON found under {nuclei_root}")

    rows = [compute_features(path, tissue_root, args.pixel_size_um, near_radii_um) for path in files]
    output = Path(args.output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    print(f"Wrote {len(rows)} rows to {output}")


if __name__ == "__main__":
    main()

