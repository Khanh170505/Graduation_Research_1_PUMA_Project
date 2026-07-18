# Hướng Dẫn Train Lại: Foundation Features + Efficient-UNet Adapter

Paper tham chiếu: Leveraging Pathology Foundation Models for Panoptic Segmentation of Melanoma in H&E Images.

Folder này không có official repo public rõ ràng. Code ở đây là adapter thực dụng để thử hướng foundation features trong project PUMA hiện tại.

## Mục Tiêu Kỹ Thuật

Hướng paper mô tả:

- Dùng pathology foundation model như Virchow2 để trích đặc trưng.
- Ghép feature foundation với RGB hoặc decoder segmentation.
- Dùng Efficient-UNet/fusion decoder cho tissue segmentation.

Trong repo hiện tại, ta có hai mức:

1. Baseline chạy ngay: U-Net với `efficientnet-b0` encoder thông qua `scripts/train_tissue.py`.
2. Hướng nâng cấp: export tiles, extract foundation embeddings, train fusion decoder.

## Scripts Trong Folder

| Script | Vai trò |
| --- | --- |
| `scripts/train_efficient_unet_track1.ps1` | Gọi trainer tissue của project với `--model unet --encoder efficientnet-b0`. |
| `scripts/export_tiles_for_foundation_features.py` | Cắt ROI thành tiles để chuẩn bị extract embeddings foundation model. |
| `scripts/train_foundation_feature_tissue.ps1` | Placeholder/checklist cho training với foundation features. |

## Chuẩn Bị Trước Khi Train

1. Đã chạy `prepare-data` và `rasterize-tissue` trong project chính.
2. Có file `data/processed/tissue_masks/manifest_with_masks.csv`.
3. Đã cài dependency train hiện tại, đặc biệt `segmentation_models_pytorch`.
4. Nếu dùng foundation model: cần HuggingFace token/access và GPU đủ VRAM.

## Thứ Tự Chạy Baseline Efficient-UNet

### Bước 1: Train tissue Efficient-UNet

```powershell
cd D:\PUMA\Related_Works\03_foundation_efficient_unet
.\scripts\train_efficient_unet_track1.ps1
```

Script gọi lệnh thật:

```powershell
cd D:\PUMA
.\.venv\Scripts\python.exe scripts\train_tissue.py `
  --config configs\minimum_baseline.yaml `
  --fold 0 `
  --epochs 30 `
  --image-size 512 `
  --batch-size 2 `
  --model unet `
  --encoder efficientnet-b0 `
  --run-dir runs\tissue_efficient_unet
```

### Bước 2: Predict và evaluate bằng pipeline chính

Sau khi có checkpoint:

```powershell
cd D:\PUMA
.\.venv\Scripts\python.exe scripts\predict_tissue.py `
  --checkpoint runs\tissue_efficient_unet\fold_0\best_checkpoint.pt `
  --manifest data\processed\tissue_masks\manifest_with_masks.csv `
  --fold 0 `
  --output-dir predictions\tissue_efficient_unet\fold_0

.\.venv\Scripts\python.exe scripts\evaluate_tissue_fold.py `
  --manifest data\processed\tissue_masks\manifest_with_masks.csv `
  --pred-dir predictions\tissue_efficient_unet\fold_0 `
  --fold 0 `
  --output-json reports\tissue_efficient_unet_fold_0_summary.json
```

## Thứ Tự Chạy Hướng Foundation Features

### Bước 1: Export tiles

```powershell
cd D:\PUMA
.\.venv\Scripts\python.exe Related_Works\03_foundation_efficient_unet\scripts\export_tiles_for_foundation_features.py `
  --manifest data\processed\tissue_masks\manifest_with_masks.csv `
  --output-dir Related_Works\03_foundation_efficient_unet\data_prepared\tiles `
  --tile-size 512 `
  --stride 512
```

### Bước 2: Đọc checklist foundation training

```powershell
cd D:\PUMA\Related_Works\03_foundation_efficient_unet
.\scripts\train_foundation_feature_tissue.ps1
```

### Bước 3: Extract embeddings

Phần này chưa tự động hóa vì phụ thuộc model cụ thể:

- `paige-ai/Virchow2`
- `MahmoodLab/UNI`
- `owkin/phikon`
- hoặc model pathology foundation khác.

Output mong muốn là embedding per tile, sau đó reconstruct thành feature map theo ROI.

### Bước 4: Train fusion decoder

Cần code thêm model nhận RGB + embedding map. Đây là bước nghiên cứu tiếp theo, không phải script sẵn có.

## Output Cần Kỳ Vọng

- Baseline Efficient-UNet checkpoint: `runs/tissue_efficient_unet/fold_0/best_checkpoint.pt`.
- Tile manifest cho foundation feature extraction trong `data_prepared/tiles`.
- Report Dice tissue trong `reports/tissue_efficient_unet_fold_0_summary.json`.

