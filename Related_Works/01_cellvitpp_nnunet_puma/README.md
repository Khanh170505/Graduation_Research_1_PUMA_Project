# 01 - CellViT++ + nnU-Net PUMA Solution

Paper: **Cracking the PUMA Challenge in 24 Hours with CellViT++ and nnU-Net**  
Source: https://arxiv.org/abs/2503.12269  
Official code: https://github.com/TIO-IKIM/PUMA

## Ý Tưởng Chính

- Tissue segmentation: nnU-Net 2D, pretrained trên NSCLC tissue dataset rồi fine-tune PUMA.
- Nuclei: CellViT++ dùng CellViT-SAM-H backbone, train classifier head cho PUMA nuclei classes.
- Paper báo cáo tissue Dice `0.750`, cao hơn baseline `0.629`; nuclei tương đương baseline.

## Vì Sao Quan Trọng Cho Project Hiện Tại

Đây là baseline cạnh tranh gần nhất với setup PUMA thật:

- Có Docker submission path.
- Có train instructions.
- Có hướng rõ để thay tissue U-Net hiện tại bằng nnU-Net.
- Có hướng thay nuclei center heatmap bằng CellViT++.

## Cài Đặt

```powershell
cd D:\PUMA\Related_Works\01_cellvitpp_nnunet_puma
.\scripts\setup_official.ps1
```

Script sẽ clone official repo vào `official\PUMA`.

## Train Lại Tissue nnU-Net Track 1

```powershell
cd D:\PUMA\Related_Works\01_cellvitpp_nnunet_puma
.\scripts\train_nnunet_track1.ps1
```

Bạn cần chuẩn bị thêm:

- NSCLC pretraining dataset từ Zenodo theo README official.
- PUMA tissue dataset convert sang nnU-Net format.
- GPU đủ lớn cho nnU-Net 2D 512 patch.

## Train Lại CellViT++ Track 1

```powershell
cd D:\PUMA\Related_Works\01_cellvitpp_nnunet_puma
.\scripts\train_cellvitpp_track1.ps1
```

Bạn cần tải:

- `CellViT-SAM-H-x40-AMP.pth`
- dataset nuclei đã preprocess theo CellViT++ format.

## Build Submission Theo Official Repo

```powershell
cd D:\PUMA\Related_Works\01_cellvitpp_nnunet_puma
.\scripts\build_submission.ps1
```

Lưu ý: script chỉ build sau khi bạn đã đặt weights vào đúng vị trí official repo yêu cầu.

