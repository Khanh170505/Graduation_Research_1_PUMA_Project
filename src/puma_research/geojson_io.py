from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np


@dataclass
class PolygonObject:
    label: str
    points: list[tuple[float, float]]
    score: float = 1.0
    object_id: str | None = None

    @property
    def centroid(self) -> tuple[float, float]:
        arr = np.asarray(self.points, dtype=np.float64)
        return float(arr[:, 0].mean()), float(arr[:, 1].mean())


def _classification_name(properties: dict[str, Any]) -> str | None:
    classification = properties.get("classification")
    if isinstance(classification, dict):
        name = classification.get("name")
        if name:
            return str(name)
    for key in ("name", "label", "class"):
        if key in properties:
            return str(properties[key])
    return None


def _polygon_rings(geometry: dict[str, Any]) -> Iterable[list[list[float]]]:
    gtype = geometry.get("type")
    coords = geometry.get("coordinates", [])
    if gtype == "Polygon":
        if coords:
            yield coords[0]
    elif gtype == "MultiPolygon":
        for polygon in coords:
            if polygon:
                yield polygon[0]


def read_geojson(
    path: str | Path,
    *,
    collapse_track: int | None = None,
    split_multipolygons: bool = False,
) -> list[PolygonObject]:
    from .labels import collapse_track2_label

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    objects: list[PolygonObject] = []
    for feature in data.get("features", []):
        geometry = feature.get("geometry") or {}
        properties = feature.get("properties") or {}
        label = _classification_name(properties)
        if not label:
            continue
        if collapse_track:
            label = collapse_track2_label(label, collapse_track)
        score = float(properties.get("score", 1.0))
        rings = list(_polygon_rings(geometry))
        if split_multipolygons:
            for ring in rings:
                points = [(float(x), float(y)) for x, y, *_ in ring]
                if len(points) >= 3:
                    objects.append(PolygonObject(label=label, points=points, score=score, object_id=feature.get("id")))
        else:
            points = [(float(x), float(y)) for ring in rings for x, y, *_ in ring]
            if len(points) >= 3:
                objects.append(PolygonObject(label=label, points=points, score=score, object_id=feature.get("id")))
    return objects


def write_multiple_polygons(path: str | Path, objects: Iterable[PolygonObject]) -> None:
    payload = {
        "type": "Multiple polygons",
        "polygons": [
            {
                "name": obj.label,
                "score": float(obj.score),
                "path_points": [[float(x), float(y), 0.0] for x, y in obj.points],
            }
            for obj in objects
        ],
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def read_multiple_polygons(path: str | Path) -> list[PolygonObject]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    objects = []
    for item in data.get("polygons", []):
        points = [(float(x), float(y)) for x, y, *_ in item.get("path_points", [])]
        if len(points) >= 3:
            objects.append(
                PolygonObject(
                    label=str(item["name"]),
                    points=points,
                    score=float(item.get("score", 1.0)),
                )
            )
    return objects
