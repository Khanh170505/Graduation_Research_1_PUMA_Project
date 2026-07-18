# Hướng Dẫn Train Lại: CellViT++ Framework Reference

Paper tham chiếu: CellViT++: Energy-Efficient and Adaptive Cell Segmentation and Classification Using Foundation Models.

Official source trong folder này: `official/CellViT-plus-plus`.

## Mục Tiêu Kỹ Thuật

CellViT++ dùng foundation-style CellViT backbone để detect/segment cells, sau đó train classifier head cho taxonomy mới.

Trong PUMA, hướng dùng thực dụng nhất là:

- Dùng checkpoint CellViT-SAM-H.
- Chuẩn bị PUMA nuclei dataset theo format CellViT++.
- Train classifier head cho Track 1 hoặc Track 2.

## Scripts Trong Folder

| Script | Vai trò |
| --- | --- |
| `scripts/setup_cellvitpp.ps1` | Clone official CellViT++ repo. |
| `scripts/train_classifier_head_track1.ps1` | In command train classifier head Track 1 dựa trên config PUMA official. |

## Chuẩn Bị Trước Khi Train

1. Tải CellViT checkpoint, ví dụ `CellViT-SAM-H-x40-AMP.pth`.
2. Chuẩn bị PUMA nuclei dataset theo format CellViT++.
3. Có file split `train.csv` và `val.csv`.
4. Sửa YAML config từ official PUMA repo:

```text
D:\PUMA\Related_Works\01_cellvitpp_nnunet_puma\official\PUMA\cellvitpp-train\track-1\training-configuration.yaml
```

Các field cần sửa:

- `dataset_path`
- `train_filelist`
- `val_filelist`
- `cellvit_path`
- `log_dir`
- `wandb_dir`

## Thứ Tự Chạy

### Bước 1: Clone official CellViT++

```powershell
cd D:\PUMA\Related_Works\06_cellvitpp_reference
.\scripts\setup_cellvitpp.ps1
```

### Bước 2: Cài dependencies

Theo README official, ưu tiên conda nếu chạy Linux/GPU. Trên Windows, có thể cần WSL2 hoặc Docker nếu dependency như CuPy/OpenSlide khó cài.

```powershell
cd D:\PUMA\Related_Works\06_cellvitpp_reference\official\CellViT-plus-plus
python -m pip install -r requirements.txt
python check_environment.py
```

### Bước 3: Sửa config Track 1

Mở:

```text
D:\PUMA\Related_Works\01_cellvitpp_nnunet_puma\official\PUMA\cellvitpp-train\track-1\training-configuration.yaml
```

Đảm bảo paths trỏ về máy hiện tại, không còn `/home/jovyan/...`.

### Bước 4: Train classifier head

```powershell
cd D:\PUMA\Related_Works\06_cellvitpp_reference
.\scripts\train_classifier_head_track1.ps1
```

Lệnh train thật:

```powershell
cd D:\PUMA\Related_Works\06_cellvitpp_reference\official\CellViT-plus-plus
python cellvit\train_cell_classifier_head.py --config D:\PUMA\Related_Works\01_cellvitpp_nnunet_puma\official\PUMA\cellvitpp-train\track-1\training-configuration.yaml
```

### Bước 5: Evaluate/inference bằng CellViT++ official

Xem help:

```powershell
cd D:\PUMA\Related_Works\06_cellvitpp_reference\official\CellViT-plus-plus
python cellvit\detect_cells.py --help
python cellvit\training\evaluate\inference_cellvit_experiment_detection.py --help
```

Sau khi có classifier head, dùng `detect_cells.py` với `--classifier_path` để chạy inference trên ROI/WSI.

## Output Cần Kỳ Vọng

- Classifier head checkpoint trong `log_dir`.
- Inference cell/nuclei predictions từ CellViT++.
- Sau đó cần converter sang PUMA nuclei JSON nếu muốn dùng evaluator hiện tại.

## Chưa Tự Động Hóa

- PUMA nuclei GeoJSON -> CellViT++ detection/classification dataset.
- CellViT++ output -> PUMA official JSON.
- Docker hóa CellViT++ riêng cho PUMA submission.

