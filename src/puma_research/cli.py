from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .data_prep import build_manifest, class_stats, extract_archives, make_folds
from .geojson_io import PolygonObject, write_multiple_polygons
from .labels import get_track_spec
from .metrics import evaluate_nuclei_files, tissue_dice
from .rasterize import rasterize_manifest_tissue
from .refiner import build_tissue_prior, refine_instances


def cmd_prepare_data(args: argparse.Namespace) -> None:
    processed = Path(args.output_dir)
    extract_archives(args.data_root, processed)
    manifest = processed / "manifest.csv"
    build_manifest(processed, manifest)
    make_folds(manifest, processed / "folds.csv", folds=args.folds, seed=args.seed)
    class_stats(manifest, processed / "class_stats.json")
    print(f"Wrote {manifest}")
    print(f"Wrote {processed / 'folds.csv'}")
    print(f"Wrote {processed / 'class_stats.json'}")


def cmd_rasterize_tissue(args: argparse.Namespace) -> None:
    rasterize_manifest_tissue(args.manifest, args.output_dir, image_size=(args.width, args.height))
    print(f"Wrote tissue masks under {args.output_dir}")


def cmd_eval_tissue(args: argparse.Namespace) -> None:
    scores = tissue_dice(args.gt_mask, args.pred_mask)
    print(json.dumps(scores, indent=2))


def cmd_eval_nuclei(args: argparse.Namespace) -> None:
    spec = get_track_spec(args.track)
    scores = evaluate_nuclei_files(args.gt_geojson, args.pred_json, classes=spec.nuclei_classes)
    print(json.dumps(scores, indent=2))


def cmd_build_prior(args: argparse.Namespace) -> None:
    prior = build_tissue_prior(args.instances_csv, args.output_json)
    print(json.dumps(prior, indent=2))


def cmd_refine(args: argparse.Namespace) -> None:
    spec = get_track_spec(args.track)
    df = refine_instances(
        args.instances_csv,
        args.prior_json,
        args.output_csv,
        classes=spec.nuclei_classes,
        prior_strength=args.prior_strength,
        graph_strength=args.graph_strength,
        graph_k=args.graph_k,
        graph_radius=args.graph_radius,
    )
    print(f"Wrote {args.output_csv} with {len(df)} instances")


def cmd_instances_to_json(args: argparse.Namespace) -> None:
    df = pd.read_csv(args.instances_csv)
    label_column = args.label_column
    score_column = args.score_column
    objects = []
    for row in df.itertuples(index=False):
        x = float(getattr(row, args.x_column))
        y = float(getattr(row, args.y_column))
        radius = float(getattr(row, args.radius_column)) if args.radius_column and hasattr(row, args.radius_column) else args.default_radius
        label = str(getattr(row, label_column))
        score = float(getattr(row, score_column)) if score_column and hasattr(row, score_column) else 1.0
        points = [
            (x - radius, y - radius),
            (x + radius, y - radius),
            (x + radius, y + radius),
            (x - radius, y + radius),
        ]
        objects.append(PolygonObject(label=label, points=points, score=score))
    write_multiple_polygons(args.output_json, objects)
    print(f"Wrote {args.output_json}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="puma", description="PUMA research utilities")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare-data", help="Extract downloaded PUMA zips and build manifest/folds/stats")
    p.add_argument("--data-root", default=".")
    p.add_argument("--output-dir", default="data/processed")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=2026)
    p.set_defaults(func=cmd_prepare_data)

    p = sub.add_parser("rasterize-tissue", help="Rasterize tissue GeoJSON annotations into official ID masks")
    p.add_argument("--manifest", required=True)
    p.add_argument("--output-dir", default="data/processed/tissue_masks")
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--height", type=int, default=1024)
    p.set_defaults(func=cmd_rasterize_tissue)

    p = sub.add_parser("eval-tissue", help="Evaluate one tissue mask pair")
    p.add_argument("--gt-mask", required=True)
    p.add_argument("--pred-mask", required=True)
    p.set_defaults(func=cmd_eval_tissue)

    p = sub.add_parser("eval-nuclei", help="Evaluate one nuclei prediction JSON against one GeoJSON")
    p.add_argument("--track", type=int, choices=[1, 2], required=True)
    p.add_argument("--gt-geojson", required=True)
    p.add_argument("--pred-json", required=True)
    p.set_defaults(func=cmd_eval_nuclei)

    p = sub.add_parser("build-prior", help="Build tissue-conditioned class priors from OOF instance CSV")
    p.add_argument("--instances-csv", required=True)
    p.add_argument("--output-json", default="artifacts/tissue_prior.json")
    p.set_defaults(func=cmd_build_prior)

    p = sub.add_parser("refine", help="Apply tissue prior and graph smoothing to instance probabilities")
    p.add_argument("--track", type=int, choices=[1, 2], required=True)
    p.add_argument("--instances-csv", required=True)
    p.add_argument("--prior-json", required=True)
    p.add_argument("--output-csv", required=True)
    p.add_argument("--prior-strength", type=float, default=0.35)
    p.add_argument("--graph-strength", type=float, default=0.15)
    p.add_argument("--graph-k", type=int, default=8)
    p.add_argument("--graph-radius", type=float, default=80.0)
    p.set_defaults(func=cmd_refine)

    p = sub.add_parser("instances-to-json", help="Convert centroid instance CSV to official Multiple Polygons JSON")
    p.add_argument("--instances-csv", required=True)
    p.add_argument("--output-json", required=True)
    p.add_argument("--label-column", default="refined_class")
    p.add_argument("--score-column", default="refined_score")
    p.add_argument("--x-column", default="x")
    p.add_argument("--y-column", default="y")
    p.add_argument("--radius-column", default="")
    p.add_argument("--default-radius", type=float, default=6.0)
    p.set_defaults(func=cmd_instances_to_json)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
