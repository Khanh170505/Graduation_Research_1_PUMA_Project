from __future__ import annotations

from dataclasses import dataclass


TISSUE_ID_TO_NAME = {
    0: "background",
    1: "tissue_stroma",
    2: "tissue_blood_vessel",
    3: "tissue_tumor",
    4: "tissue_epidermis",
    5: "tissue_necrosis",
}

TISSUE_GEOJSON_TO_ID = {
    "tissue_white_background": 0,
    "tissue_stroma": 1,
    "tissue_blood_vessel": 2,
    "tissue_tumor": 3,
    "tissue_epidermis": 4,
    "tissue_necrosis": 5,
}

TRACK2_NUCLEI = [
    "nuclei_tumor",
    "nuclei_lymphocyte",
    "nuclei_plasma_cell",
    "nuclei_histiocyte",
    "nuclei_melanophage",
    "nuclei_neutrophil",
    "nuclei_stroma",
    "nuclei_epithelium",
    "nuclei_endothelium",
    "nuclei_apoptosis",
]

TRACK1_NUCLEI = [
    "nuclei_tumor",
    "nuclei_lymphocyte",
    "nuclei_other",
]

TRACK2_TO_TRACK1 = {
    "nuclei_tumor": "nuclei_tumor",
    "nuclei_lymphocyte": "nuclei_lymphocyte",
    "nuclei_plasma_cell": "nuclei_lymphocyte",
    "nuclei_histiocyte": "nuclei_other",
    "nuclei_melanophage": "nuclei_other",
    "nuclei_neutrophil": "nuclei_other",
    "nuclei_stroma": "nuclei_other",
    "nuclei_epithelium": "nuclei_other",
    "nuclei_endothelium": "nuclei_other",
    "nuclei_apoptosis": "nuclei_other",
}


@dataclass(frozen=True)
class TrackSpec:
    track: int
    nuclei_classes: list[str]
    nuclei_output_file: str


def get_track_spec(track: int) -> TrackSpec:
    if track == 1:
        return TrackSpec(1, TRACK1_NUCLEI, "melanoma-3-class-nuclei-segmentation.json")
    if track == 2:
        return TrackSpec(2, TRACK2_NUCLEI, "melanoma-10-class-nuclei-segmentation.json")
    raise ValueError(f"Unsupported track: {track}")


def collapse_track2_label(label: str, track: int) -> str:
    if track == 2:
        return label
    if label not in TRACK2_TO_TRACK1:
        raise KeyError(f"Unknown PUMA nuclei label: {label}")
    return TRACK2_TO_TRACK1[label]
