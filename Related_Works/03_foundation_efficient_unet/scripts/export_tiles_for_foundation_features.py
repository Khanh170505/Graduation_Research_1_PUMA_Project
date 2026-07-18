from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export PUMA ROI tiles for foundation-model feature extraction.")
    parser.add_argument("--manifest", required=True, help="CSV with sample_id and image columns.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument("--limit", type=int, default=0, help="Optional number of ROIs for smoke testing.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    frame = pd.read_csv(args.manifest)
    if args.limit:
        frame = frame.head(args.limit)

    output_dir = Path(args.output_dir)
    tile_dir = output_dir / "images"
    tile_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "tiles.csv"

    rows: list[dict[str, object]] = []
    for row in tqdm(frame.itertuples(index=False), total=len(frame)):
        sample_id = str(row.sample_id)
        image_path = Path(str(row.image))
        with Image.open(image_path).convert("RGB") as image:
            width, height = image.size
            for y in range(0, max(height - args.tile_size + 1, 1), args.stride):
                for x in range(0, max(width - args.tile_size + 1, 1), args.stride):
                    tile = image.crop((x, y, x + args.tile_size, y + args.tile_size))
                    out_name = f"{sample_id}_x{x}_y{y}.png"
                    out_path = tile_dir / out_name
                    tile.save(out_path)
                    rows.append(
                        {
                            "sample_id": sample_id,
                            "tile_path": str(out_path),
                            "source_image": str(image_path),
                            "x": x,
                            "y": y,
                            "tile_size": args.tile_size,
                            "width": width,
                            "height": height,
                        }
                    )

    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["sample_id", "tile_path", "source_image", "x", "y", "tile_size", "width", "height"],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} tiles to {tile_dir}")
    print(f"Wrote manifest to {manifest_path}")


if __name__ == "__main__":
    main()

