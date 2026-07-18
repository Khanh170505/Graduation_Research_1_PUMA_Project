# Hướng Dẫn Train Lại: CellViT++ + nnU-Net PUMA

Paper: Cracking the PUMA Challenge in 24 Hours with CellViT++ and nnU-Net.

Official source trong folder này: `official/PUMA`.

## Mục Tiêu Kỹ Thuật

Pipeline của paper gồm hai nhánh chính:

- Tissue segmentation: nnU-Net 2D, có thể pretrain trên NSCLC rồi fine-tune PUMA.
- Nuclei segmentation/classification: CellViT++ với backbone CellViT-SAM-H, train classifier head cho PUMA Track 1 hoặc Track 2.

## Scripts Trong Folder

| Script | Vai trò |
| --- | --- |
| `scripts/setup_official.ps1` | Clone official repo `TIO-IKIM/PUMA` vào `official/PUMA`. |
| `scripts/train_nnunet_track1.ps1` | In và cấu hình lệnh train nnU-Net tissue Track 1. Script không tự convert data. |
| `scripts/train_cellvitpp_track1.ps1` | In lệnh train CellViT++ classifier head Track 1 bằng config official. |
| `scripts/build_submission.ps1` | Build Docker submission Track 1 sau khi đã đặt đúng checkpoints. |

## Chuẩn Bị Trước Khi Train

1. Đã có PUMA dataset đầy đủ ở `D:\PUMA`.
2. Convert tissue annotations sang nnU-Net format, dataset id official dùng là `998`.
3. Nếu muốn tái lập paper sát nhất: tải NSCLC pretraining dataset theo README official và convert dataset id `999`.
4. Tải CellViT-SAM-H checkpoint: `CellViT-SAM-H-x40-AMP.pth`.
5. Chuẩn bị nuclei dataset theo format CellViT++ hoặc tải bản preprocessed nếu official còn cung cấp.
6. GPU CUDA nên có VRAM lớn; CellViT-SAM-H khá nặng.

## Thứ Tự Chạy

### Bước 1: Clone official repo

```powershell
cd D:\PUMA\Related_Works\01_cellvitpp_nnunet_puma
.\scripts\setup_official.ps1
```

### Bước 2: Cài adapted nnU-Net của official repo

```powershell
cd D:\PUMA\Related_Works\01_cellvitpp_nnunet_puma\official\PUMA\nnunet-train\nnUNet
python -m pip install -e .
```

### Bước 3: Set nnU-Net folders và xem lệnh train tissue

```powershell
cd D:\PUMA\Related_Works\01_cellvitpp_nnunet_puma
.\scripts\train_nnunet_track1.ps1
```

Sau khi data đã đúng nnU-Net format, lệnh train cơ bản là:

```powershell
nnUNetv2_plan_and_preprocess -d 998
nnUNetv2_train 998 2d 0
```

Nếu có checkpoint pretrain NSCLC:

```powershell
.\scripts\train_nnunet_track1.ps1 -PretrainedCheckpoint "D:\path\to\checkpoint_best.pth"
nnUNetv2_train 998 2d 0 -pretrained_weights "D:\path\to\checkpoint_best.pth"
```

### Bước 4: Chỉnh config CellViT++

Mở file:

```text
official\PUMA\cellvitpp-train\track-1\training-configuration.yaml
```

Cần sửa tối thiểu:

- `dataset_path`
- `train_filelist`
- `val_filelist`
- `cellvit_path`
- `log_dir`
- `wandb_dir`

### Bước 5: Train CellViT++ classifier head

```powershell
cd D:\PUMA\Related_Works\01_cellvitpp_nnunet_puma
.\scripts\train_cellvitpp_track1.ps1
```

Lệnh train thật sau khi sửa config:

```powershell
cd D:\PUMA\Related_Works\01_cellvitpp_nnunet_puma\official\PUMA\cellvitpp-train\CellViT-plus-plus
python cellvit\train_cell_classifier_head.py --config D:\PUMA\Related_Works\01_cellvitpp_nnunet_puma\official\PUMA\cellvitpp-train\track-1\training-configuration.yaml
```

### Bước 6: Build Docker submission

Chỉ chạy bước này sau khi đã có checkpoint tissue và nuclei đặt đúng vị trí official README yêu cầu.

```powershell
cd D:\PUMA\Related_Works\01_cellvitpp_nnunet_puma
.\scripts\build_submission.ps1
```

## Output Cần Kỳ Vọng

- nnU-Net tissue checkpoint: `checkpoint_best.pth`.
- CellViT++ classifier head checkpoint/log trong `log_dir`.
- Docker tar.gz Track 1 nếu chạy `build_submission.ps1`.

## Chưa Tự Động Hóa

- Converter PUMA tissue sang nnU-Net format.
- Converter PUMA nuclei sang CellViT++ format.
- Tải checkpoint lớn từ GDrive/Zenodo.

