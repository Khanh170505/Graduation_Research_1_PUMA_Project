from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image
from sklearn.metrics import classification_report, f1_score

from puma_research.geojson_io import read_geojson
from puma_research.labels import collapse_track2_label, get_track_spec
from puma_research.training import (
    BestCheckpointState,
    class_balanced_weights,
    focal_cross_entropy,
    sample_weights_from_labels,
    save_checkpoint,
)


def build_instance_table(manifest: pd.DataFrame, track: int) -> pd.DataFrame:
    rows = []
    for row in manifest.itertuples(index=False):
        for obj in read_geojson(row.nuclei_geojson):
            x, y = obj.centroid
            rows.append(
                {
                    "sample_id": row.sample_id,
                    "image": row.image,
                    "fold": row.fold,
                    "x": x,
                    "y": y,
                    "label": collapse_track2_label(obj.label, track),
                }
            )
    return pd.DataFrame(rows)


class NucleiCropDataset:
    def __init__(self, frame: pd.DataFrame, classes: list[str], crop_size: int):
        self.frame = frame.reset_index(drop=True)
        self.classes = classes
        self.class_to_idx = {label: idx for idx, label in enumerate(classes)}
        self.crop_size = crop_size

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int):
        import torch

        row = self.frame.iloc[idx]
        image = Image.open(row["image"]).convert("RGB")
        half = self.crop_size // 2
        x = int(round(row["x"]))
        y = int(round(row["y"]))
        crop = image.crop((x - half, y - half, x + half, y + half)).resize((self.crop_size, self.crop_size), Image.Resampling.BILINEAR)
        arr = np.asarray(crop, dtype=np.float32).transpose(2, 0, 1) / 255.0
        return torch.from_numpy(arr), torch.tensor(self.class_to_idx[row["label"]], dtype=torch.long)


def build_classifier(num_classes: int):
    from torch import nn

    return nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
        nn.Conv2d(64, 128, 3, padding=1),
        nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(128, num_classes),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a compact PUMA nuclei crop classifier.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--track", type=int, choices=[1, 2], required=True)
    parser.add_argument("--manifest", default="data/processed/folds.csv")
    parser.add_argument("--run-dir", default="runs/nuclei")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--crop-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--loss", choices=["ce", "weighted_ce", "focal"], default="focal")
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--class-weight-power", type=float, default=0.5)
    parser.add_argument("--sampler", choices=["shuffle", "class_balanced"], default="class_balanced")
    parser.add_argument("--checkpoint-metric", choices=["valid_macro_f1", "valid_acc", "valid_micro_f1"], default="valid_macro_f1")
    args = parser.parse_args()

    try:
        import torch
        import torch.nn.functional as F
        from torch.utils.data import DataLoader, WeightedRandomSampler
    except ImportError as exc:
        raise SystemExit('Missing training dependency. Run: python -m pip install -e ".[train]"') from exc

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    spec = get_track_spec(args.track)
    manifest = pd.read_csv(args.manifest)
    instances = build_instance_table(manifest, args.track)
    train_df = instances[instances["fold"] != args.fold]
    valid_df = instances[instances["fold"] == args.fold]
    if train_df.empty or valid_df.empty:
        raise SystemExit(f"Fold {args.fold} has empty train/valid instances in {args.manifest}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_classifier(len(spec.nuclei_classes)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    class_weight_values = class_balanced_weights(train_df["label"].tolist(), spec.nuclei_classes, power=args.class_weight_power)
    class_weights = torch.tensor(class_weight_values, dtype=torch.float32, device=device)

    def criterion(logits, target):
        if args.loss == "ce":
            return F.cross_entropy(logits, target)
        if args.loss == "weighted_ce":
            return F.cross_entropy(logits, target, weight=class_weights)
        return focal_cross_entropy(logits, target, weight=class_weights, gamma=args.focal_gamma)

    train_dataset = NucleiCropDataset(train_df, spec.nuclei_classes, args.crop_size)
    train_sampler = None
    shuffle_train = True
    if args.sampler == "class_balanced":
        train_sampler = WeightedRandomSampler(
            sample_weights_from_labels(train_df["label"].tolist(), spec.nuclei_classes),
            num_samples=len(train_df),
            replacement=True,
        )
        shuffle_train = False
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=shuffle_train, sampler=train_sampler, num_workers=0)
    valid_loader = DataLoader(NucleiCropDataset(valid_df, spec.nuclei_classes, args.crop_size), batch_size=args.batch_size, shuffle=False, num_workers=0)

    run_dir = Path(args.run_dir) / f"track_{args.track}" / f"fold_{args.fold}"
    run_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best = BestCheckpointState(mode="max")

    def checkpoint_payload() -> dict:
        return {
            "model": model.state_dict(),
            "classes": spec.nuclei_classes,
            "config": config,
            "history": history,
            "crop_size": args.crop_size,
            "track": args.track,
            "loss": args.loss,
            "focal_gamma": args.focal_gamma,
            "class_weight_power": args.class_weight_power,
            "class_weights": {label: float(weight) for label, weight in zip(spec.nuclei_classes, class_weight_values)},
            "sampler": args.sampler,
            "best_metric_name": args.checkpoint_metric,
            "best_metric": best.best_metric,
            "best_epoch": best.best_epoch,
        }

    print(
        json.dumps(
            {
                "train_instances": int(len(train_df)),
                "valid_instances": int(len(valid_df)),
                "train_class_counts": train_df["label"].value_counts().reindex(spec.nuclei_classes).fillna(0).astype(int).to_dict(),
                "loss": args.loss,
                "sampler": args.sampler,
                "checkpoint_metric": args.checkpoint_metric,
                "class_weights": {label: float(weight) for label, weight in zip(spec.nuclei_classes, class_weight_values)},
                "device": device,
            },
            indent=2,
        )
    )

    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total += float(loss.item())
        model.eval()
        correct = total_seen = 0
        y_true = []
        y_pred = []
        with torch.no_grad():
            for x, y in valid_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x).argmax(dim=1)
                correct += int((pred == y).sum().item())
                total_seen += int(y.numel())
                y_true.extend(y.cpu().numpy().tolist())
                y_pred.extend(pred.cpu().numpy().tolist())
        labels = list(range(len(spec.nuclei_classes)))
        report = classification_report(y_true, y_pred, labels=labels, target_names=spec.nuclei_classes, output_dict=True, zero_division=0)
        row = {
            "epoch": epoch,
            "train_loss": total / max(len(train_loader), 1),
            "valid_acc": correct / max(total_seen, 1),
            "valid_macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
            "valid_micro_f1": float(f1_score(y_true, y_pred, labels=labels, average="micro", zero_division=0)),
        }
        for label in spec.nuclei_classes:
            row[f"valid_f1_{label}"] = float(report[label]["f1-score"])
            row[f"valid_recall_{label}"] = float(report[label]["recall"])
        history.append(row)
        print(json.dumps(row))
        if best.update(epoch, row[args.checkpoint_metric]):
            save_checkpoint(run_dir / "best_checkpoint.pt", checkpoint_payload())

    save_checkpoint(run_dir / "checkpoint.pt", checkpoint_payload())
    (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Wrote {run_dir / 'checkpoint.pt'}")
    if best.best_epoch is not None:
        print(f"Wrote {run_dir / 'best_checkpoint.pt'} from epoch {best.best_epoch}")


if __name__ == "__main__":
    main()
