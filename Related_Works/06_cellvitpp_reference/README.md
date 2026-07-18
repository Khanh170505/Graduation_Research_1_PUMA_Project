# 06 - CellViT++ Framework Reference

Paper: **CellViT++: Energy-Efficient and Adaptive Cell Segmentation and Classification Using Foundation Models**  
Source: https://arxiv.org/abs/2501.05269  
Code: https://github.com/TIO-IKIM/CellViT-plus-plus

## Vì Sao Quan Trọng

CellViT++ là framework nuclei/cell segmentation dựa trên foundation model encoder. PUMA paper `01_cellvitpp_nnunet_puma` dùng CellViT++ cho nuclei.

Project hiện tại có thể dùng CellViT++ theo hai mức:

1. Dùng official PUMA repo đã chuẩn bị config PUMA.
2. Dùng CellViT++ repo gốc để thử backbone/checkpoint mới hoặc train classifier head riêng.

## Cài Đặt

```powershell
cd D:\PUMA\Related_Works\06_cellvitpp_reference
.\scripts\setup_cellvitpp.ps1
```

## Train Classifier Head Track 1

```powershell
.\scripts\train_classifier_head_track1.ps1
```

Bạn cần dataset nuclei đã preprocess theo CellViT++ format và checkpoint foundation backbone.

