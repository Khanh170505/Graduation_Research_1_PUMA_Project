from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from .geojson_io import read_geojson
from .labels import TISSUE_GEOJSON_TO_ID


def polygon_to_int_points(points: list[tuple[float, float]]) -> list[tuple[int, int]]:
    return [(int(round(x)), int(round(y))) for x, y in points]


def rasterize_tissue_geojson(geojson_path: str | Path, output_path: str | Path, image_size: tuple[int, int] = (1024, 1024)) -> None:
    mask = Image.new("L", image_size, 0)
    draw = ImageDraw.Draw(mask)
    for obj in read_geojson(geojson_path, split_multipolygons=True):
        value = TISSUE_GEOJSON_TO_ID.get(obj.label)
        if value is None:
            continue
        draw.polygon(polygon_to_int_points(obj.points), fill=int(value))
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    mask.save(output_path)


def rasterize_manifest_tissue(manifest_csv: str | Path, output_dir: str | Path, image_size: tuple[int, int] = (1024, 1024)) -> pd.DataFrame:
    df = pd.read_csv(manifest_csv)
    output_dir = Path(output_dir)
    rows = []
    for row in df.itertuples(index=False):
        out = output_dir / f"{row.sample_id}_tissue_mask.tif"
        rasterize_tissue_geojson(row.tissue_geojson, out, image_size=image_size)
        rows.append({"sample_id": row.sample_id, "tissue_mask": out.as_posix()})
    masks = pd.DataFrame(rows)
    result = df.merge(masks, on="sample_id", how="left")
    result.to_csv(Path(output_dir) / "manifest_with_masks.csv", index=False)
    return result


def tissue_at_points(mask_path: str | Path, points: list[tuple[float, float]]) -> list[int]:
    mask = np.asarray(Image.open(mask_path), dtype=np.uint8)
    h, w = mask.shape[:2]
    values = []
    for x, y in points:
        xi = min(max(int(round(x)), 0), w - 1)
        yi = min(max(int(round(y)), 0), h - 1)
        values.append(int(mask[yi, xi]))
    return values
