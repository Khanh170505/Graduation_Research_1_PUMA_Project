from __future__ import annotations

import csv
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .geojson_io import read_geojson


ZIP_MAP = {
    "roi_zip": "01_training_dataset_tif_ROIs.zip",
    "context_zip": "01_training_dataset_tif_context_ROIs.zip",
    "tissue_zip": "01_training_dataset_geojson_tissue.zip",
    "nuclei_zip": "01_training_dataset_geojson_nuclei.zip",
}


def sample_id_from_name(name: str) -> str:
    stem = Path(name).stem
    stem = stem.replace("_context", "").replace("_tissue", "").replace("_nuclei", "")
    return stem


def sample_group(sample_id: str) -> str:
    if "metastatic" in sample_id:
        return "metastatic"
    if "primary" in sample_id:
        return "primary"
    return "unknown"


def extract_archives(data_root: str | Path, output_dir: str | Path) -> dict[str, Path]:
    data_root = Path(data_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    extracted: dict[str, Path] = {}
    for key, filename in ZIP_MAP.items():
        zip_path = data_root / filename
        if not zip_path.exists():
            raise FileNotFoundError(zip_path)
        target = output_dir / filename.replace(".zip", "")
        if not target.exists():
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(output_dir)
        extracted[key] = target
    return extracted


def _iter_files(path: Path, patterns: tuple[str, ...]) -> list[Path]:
    files: list[Path] = []
    for pattern in patterns:
        files.extend(path.glob(pattern))
    return sorted(files)


def build_manifest(processed_dir: str | Path, manifest_csv: str | Path) -> pd.DataFrame:
    processed_dir = Path(processed_dir)

    def dataset_dir(name: str, patterns: tuple[str, ...]) -> Path:
        root = processed_dir / name
        if _iter_files(root, patterns):
            return root
        nested = root / name
        if _iter_files(nested, patterns):
            return nested
        return root

    paths = {
        "roi": dataset_dir("01_training_dataset_tif_ROIs", ("*.tif", "*.tiff")),
        "context": dataset_dir("01_training_dataset_tif_context_ROIs", ("*.tif", "*.tiff")),
        "tissue": dataset_dir("01_training_dataset_geojson_tissue", ("*.geojson",)),
        "nuclei": dataset_dir("01_training_dataset_geojson_nuclei", ("*.geojson",)),
    }
    rows = {}
    for tif in _iter_files(paths["roi"], ("*.tif", "*.tiff")):
        sid = sample_id_from_name(tif.name)
        rows.setdefault(sid, {})["image"] = tif.as_posix()
    for tif in _iter_files(paths["context"], ("*.tif", "*.tiff")):
        sid = sample_id_from_name(tif.name)
        rows.setdefault(sid, {})["context_image"] = tif.as_posix()
    for geo in paths["tissue"].glob("*.geojson"):
        sid = sample_id_from_name(geo.name)
        rows.setdefault(sid, {})["tissue_geojson"] = geo.as_posix()
    for geo in paths["nuclei"].glob("*.geojson"):
        sid = sample_id_from_name(geo.name)
        rows.setdefault(sid, {})["nuclei_geojson"] = geo.as_posix()

    records = []
    for sid, value in sorted(rows.items()):
        if {"image", "context_image", "tissue_geojson", "nuclei_geojson"} <= set(value):
            records.append({"sample_id": sid, "group": sample_group(sid), **value})
    df = pd.DataFrame(records)
    Path(manifest_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(manifest_csv, index=False)
    return df


def make_folds(manifest_csv: str | Path, output_csv: str | Path, folds: int = 5, seed: int = 2026) -> pd.DataFrame:
    df = pd.read_csv(manifest_csv)
    strat = df["group"].fillna("unknown").astype(str)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    df["fold"] = -1
    for fold, (_, valid_idx) in enumerate(splitter.split(df, strat)):
        df.loc[valid_idx, "fold"] = fold
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    return df


def class_stats(manifest_csv: str | Path, output_json: str | Path) -> dict[str, dict[str, int]]:
    df = pd.read_csv(manifest_csv)
    tissue = Counter()
    nuclei = Counter()
    for row in df.itertuples(index=False):
        for obj in read_geojson(row.tissue_geojson):
            tissue[obj.label] += 1
        for obj in read_geojson(row.nuclei_geojson):
            nuclei[obj.label] += 1
    stats = {"tissue_objects": dict(tissue), "nuclei_objects": dict(nuclei)}
    Path(output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(output_json).write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def write_experiment_log(path: str | Path, row: dict[str, object]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)
