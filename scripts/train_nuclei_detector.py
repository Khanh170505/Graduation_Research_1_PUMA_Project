from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from puma_research.geojson_io import read_geojson
from puma_research.training import BestCheckpointState, make_center_heatmap, save_checkpoint


class NucleiHeatmapDataset:
    def __init__(self, frame: pd.DataFrame, image_size: int, sigma: float):
        self.frame = frame.reset_index(drop=True)
        self.image_size = image_size
        self.sigma = sigma
        self.centers_by_row: list[list[tuple[float, float]]] = []
        for row in self.frame.itertuples(index=False):
            image = Image.open(row.image)
            width, height = image.size
            sx = image_size / float(width)
            sy = image_size / float(height)
            centers = [(obj.centroid[0] * sx, obj.centroid[1] * sy) for obj in read_geojson(row.nuclei_geojson)]
            self.centers_by_row.append(centers)
            image.close()

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int):
        import torch

        row = self.frame.iloc[idx]
        image = Image.open(row["image"]).convert("RGB").resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        x = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
        heatmap = make_center_heatmap(self.centers_by_row[idx], self.image_size, self.image_size, sigma=self.sigma)
        return torch.from_numpy(x), torch.from_numpy(heatmap).unsqueeze(0)


def build_heatmap_unet():
    import torch
    from torch import nn

    class Block(nn.Module):
        def __init__(self, in_ch: int, out_ch: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )

        def forward(self, x):
            return self.net(x)

    class HeatmapUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.e1 = Block(3, 32)
            self.e2 = Block(32, 64)
            self.e3 = Block(64, 128)
            self.pool = nn.MaxPool2d(2)
            self.u2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
            self.d2 = Block(128, 64)
            self.u1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
            self.d1 = Block(64, 32)
            self.head = nn.Conv2d(32, 1, 1)

        def forward(self, x):
            e1 = self.e1(x)
            e2 = self.e2(self.pool(e1))
            e3 = self.e3(self.pool(e2))
            d2 = self.d2(torch.cat([self.u2(e3), e2], dim=1))
            d1 = self.d1(torch.cat([self.u1(d2), e1], dim=1))
            return self.head(d1)

    return HeatmapUNet()


def binary_soft_dice_loss(logits, target, eps: float = 1e-6):
    import torch

    probs = torch.sigmoid(logits)
    intersection = torch.sum(probs * target)
    denominator = torch.sum(probs + target)
    return 1.0 - (2.0 * intersection + eps) / (denominator + eps)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a PUMA nuclei center heatmap detector.")
    parser.add_argument("--config", default="configs/minimum_baseline.yaml")
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--manifest", default="data/processed/folds.csv")
    parser.add_argument("--run-dir", default="runs/nuclei_detector")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--sigma", type=float, default=2.0)
    parser.add_argument("--pos-weight", type=float, default=20.0)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()

    try:
        import torch
        from torch.utils.data import DataLoader
    except ImportError as exc:
        raise SystemExit('Missing training dependency. Run: python -m pip install -e ".[train]"') from exc

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) if args.config else {}
    manifest = pd.read_csv(args.manifest)
    train_df = manifest[manifest["fold"] != args.fold]
    valid_df = manifest[manifest["fold"] == args.fold]
    if train_df.empty or valid_df.empty:
        raise SystemExit(f"Fold {args.fold} has empty train/valid split in {args.manifest}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_heatmap_unet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(args.pos_weight, dtype=torch.float32, device=device))
    train_loader = DataLoader(NucleiHeatmapDataset(train_df, args.image_size, args.sigma), batch_size=args.batch_size, shuffle=True, num_workers=0)
    valid_loader = DataLoader(NucleiHeatmapDataset(valid_df, args.image_size, args.sigma), batch_size=args.batch_size, shuffle=False, num_workers=0)

    run_dir = Path(args.run_dir) / f"fold_{args.fold}"
    run_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best = BestCheckpointState(mode="min")

    def checkpoint_payload() -> dict:
        return {
            "model": model.state_dict(),
            "config": config,
            "history": history,
            "model_name": "tiny_heatmap_unet",
            "image_size": args.image_size,
            "sigma": args.sigma,
            "best_metric_name": "valid_loss",
            "best_metric": best.best_metric,
            "best_epoch": best.best_epoch,
        }

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y) + binary_soft_dice_loss(logits, y)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item())

        model.eval()
        valid_loss = 0.0
        with torch.no_grad():
            for x, y in valid_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                loss = criterion(logits, y) + binary_soft_dice_loss(logits, y)
                valid_loss += float(loss.item())

        row = {
            "epoch": epoch,
            "train_loss": train_loss / max(len(train_loader), 1),
            "valid_loss": valid_loss / max(len(valid_loader), 1),
        }
        history.append(row)
        print(json.dumps(row))
        if best.update(epoch, row["valid_loss"]):
            save_checkpoint(run_dir / "best_checkpoint.pt", checkpoint_payload())

    save_checkpoint(run_dir / "checkpoint.pt", checkpoint_payload())
    (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Wrote {run_dir / 'checkpoint.pt'}")
    if best.best_epoch is not None:
        print(f"Wrote {run_dir / 'best_checkpoint.pt'} from epoch {best.best_epoch}")


if __name__ == "__main__":
    main()
