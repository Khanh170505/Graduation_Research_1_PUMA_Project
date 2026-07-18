# 03 - Pathology Foundation Features + Efficient-UNet

Paper: **Leveraging Pathology Foundation Models for Panoptic Segmentation of Melanoma in H&E Images**  
Source: https://link.springer.com/chapter/10.1007/978-3-031-98688-8_5

## Ý Tưởng Chính

Theo abstract Springer:

- Dùng Virchow2 pathology foundation model làm feature extractor.
- Fuse foundation features với RGB image.
- Decoder/segmentation network theo Efficient-UNet.
- Mục tiêu chính: tissue segmentation 5 tissue classes trong melanoma H&E.

## Trạng Thái Code

Paper không thấy public official repo trong nguồn mở. Folder này cung cấp implementation adapter thực dụng:

1. Baseline gần nhất có thể chạy ngay: SMP U-Net / DeepLabV3+ với EfficientNet encoder trên PUMA tissue masks.
2. Tile exporter để trích tiles cho Virchow2/Phikon/KongNet-style feature extraction.
3. Script placeholder cho foundation feature training, vì Virchow2 access thường cần HuggingFace approval/token và GPU lớn.

## Chạy Baseline Efficient-UNet Trên Project Hiện Tại

```powershell
cd D:\PUMA\Related_Works\03_foundation_efficient_unet
.\scripts\train_efficient_unet_track1.ps1
```

Script gọi lại `D:\PUMA\scripts\train_tissue.py` với `--model unet --encoder efficientnet-b0`.

## Export Tiles Cho Foundation Features

```powershell
cd D:\PUMA
.\.venv\Scripts\python.exe Related_Works\03_foundation_efficient_unet\scripts\export_tiles_for_foundation_features.py `
  --manifest data\processed\tissue_masks\manifest_with_masks.csv `
  --output-dir Related_Works\03_foundation_efficient_unet\data_prepared\tiles `
  --tile-size 512 `
  --stride 512 `
  --limit 2
```

Sau đó có thể dùng tile manifest để extract embedding bằng Virchow2/HuggingFace hoặc foundation model khác.

## Khi Có GPU Mạnh

Nâng cấp nên làm:

- Extract frozen tile embeddings từ Virchow2/UNI/Phikon/KongNet.
- Ghép embedding map vào decoder tissue segmentation.
- Train fusion decoder với tissue masks PUMA.
- So sánh với hiện tại: `runs/tissue`, `runs/tissue_rare_p025_b05`, tissue blend.

