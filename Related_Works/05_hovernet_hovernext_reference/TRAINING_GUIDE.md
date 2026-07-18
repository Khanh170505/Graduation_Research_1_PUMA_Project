# Hướng Dẫn Train Lại: HoVer-Net / HoVer-NeXt Reference

Paper tham chiếu: HoVer-Net: Simultaneous Segmentation and Classification of Nuclei in Multi-Tissue Histology Images.

Official source trong folder này: `official/hover_net`.

## Mục Tiêu Kỹ Thuật

HoVer-Net thay thế nuclei detector kiểu center heatmap bằng instance segmentation chuyên dụng:

- Branch nuclear pixel map.
- Branch horizontal/vertical distance map để tách nuclei dính nhau.
- Branch nuclear type/classification.

Với PUMA Track 1, type classes tối thiểu là:

- tumor
- lymphocyte
- other

## Scripts Trong Folder

| Script | Vai trò |
| --- | --- |
| `scripts/setup_hovernet.ps1` | Clone official HoVer-Net repo. |
| `scripts/train_hovernet_adapter_notes.ps1` | In checklist convert PUMA sang HoVer-Net format và lệnh train official. |

## Chuẩn Bị Trước Khi Train

1. Có PUMA nuclei annotations dạng GeoJSON.
2. Viết converter sang HoVer-Net `.npy` patches.
3. Mỗi patch training cần channel `[RGB, inst, type]`.
4. Sửa `official/hover_net/config.py`.
5. Tải pretrained Preact-ResNet50 weights nếu dùng theo README official.

## Thứ Tự Chạy

### Bước 1: Clone official HoVer-Net

```powershell
cd D:\PUMA\Related_Works\05_hovernet_hovernext_reference
.\scripts\setup_hovernet.ps1
```

### Bước 2: Đọc checklist adapter

```powershell
.\scripts\train_hovernet_adapter_notes.ps1
```

### Bước 3: Convert PUMA GeoJSON sang HoVer-Net patches

Chưa có script converter hoàn chỉnh trong folder này. Converter cần tạo:

```text
train_patches_path\*.npy
valid_patches_path\*.npy
```

Mỗi `.npy` cần chứa:

- RGB image patch.
- Instance id mask: background `0`, mỗi nucleus một integer id.
- Type mask: background `0`, class id cho từng nucleus.

### Bước 4: Sửa HoVer-Net config

Mở:

```text
official\hover_net\config.py
```

Cần sửa:

- `dataset_name`
- `train_dir_list`
- `log_dir`
- `nr_types`
- model mode nếu dùng `original` hoặc `fast`.

### Bước 5: Kiểm tra dataloader bằng view mode

```powershell
cd D:\PUMA\Related_Works\05_hovernet_hovernext_reference\official\hover_net
python run_train.py --view='train'
```

Nếu lỗi ở bước này, chưa nên train. Thường lỗi nằm ở format `.npy`, path hoặc `dataset.py`.

### Bước 6: Train HoVer-Net

```powershell
cd D:\PUMA\Related_Works\05_hovernet_hovernext_reference\official\hover_net
python run_train.py --gpu='0'
```

### Bước 7: Inference và convert output về PUMA JSON

Official inference:

```powershell
python run_infer.py --help
```

Sau inference, cần converter từ HoVer-Net instance/type output về PUMA-style nuclei JSON để dùng evaluator hiện tại:

```powershell
cd D:\PUMA
.\.venv\Scripts\python.exe scripts\evaluate_nuclei_detection_fold.py `
  --manifest data\processed\folds.csv `
  --pred-dir predictions\hovernet\track_1\fold_0 `
  --fold 0 `
  --track 1 `
  --output-json reports\hovernet_track_1_fold_0_summary.json
```

## Chưa Tự Động Hóa

- PUMA GeoJSON -> HoVer-Net patch converter.
- HoVer-Net output -> PUMA JSON converter.
- Tissue-aware extra channel cho type branch.

## Khi Nào Nên Làm Folder Này

Làm sau khi baseline current detector/classifier đã chạm trần. Đây là hướng có khả năng cải thiện nuclei instance F1 thật sự, nhưng chi phí engineering cao hơn CellViT++ classifier head.

