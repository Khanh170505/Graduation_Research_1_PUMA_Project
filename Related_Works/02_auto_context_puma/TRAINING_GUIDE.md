# Hướng Dẫn Train Lại: Multi-Stage Auto-Context PUMA

Paper: A Multi-Stage Auto-Context Deep Learning Framework for Tissue and Nuclei Segmentation and Classification in H&E-Stained Histological Images of Advanced Melanoma.

Official source trong folder này: `official/PumaSubmit`.

## Mục Tiêu Kỹ Thuật

Paper dùng pipeline nhiều stage, trong đó output của stage trước được dùng làm context cho stage sau:

1. Phân loại ROI là primary hoặc metastatic.
2. Tissue segmentation ban đầu bằng SegFormer, thêm U-Net riêng cho blood vessel.
3. Nuclei class-map bằng U-Net++ có tissue segmentation làm input channel, kết hợp HoVer-NeXt cho instance masks.
4. Refine tissue segmentation bằng nuclei prediction như context channel.

## Scripts Trong Folder

| Script | Vai trò |
| --- | --- |
| `scripts/setup_official.ps1` | Clone official repo `NimaTorbati/PumaSubmit`. |
| `scripts/train_stage_outline.ps1` | In thứ tự stage cần train và mapping sang project hiện tại. |
| `scripts/run_official_inference_notes.ps1` | Checklist chạy inference official sau khi tải weights. |

## Chuẩn Bị Trước Khi Train

1. Tải model weights từ HuggingFace link trong official README nếu muốn chạy inference trước.
2. Tải HoVer-NeXt weights `Hover-NeXt_all_classes` từ Zenodo official và đặt `best_model` vào đúng folder.
3. Sửa hard-coded paths trong `official/PumaSubmit/train/*.py`.
4. Sửa hard-coded paths trong `official/PumaSubmit/inference_offline.py`.
5. Chuẩn bị PUMA tissue/nuclei annotations theo đúng folder mà `LoadPumaData.py` yêu cầu.

## Thứ Tự Chạy

### Bước 1: Clone official repo

```powershell
cd D:\PUMA\Related_Works\02_auto_context_puma
.\scripts\setup_official.ps1
```

### Bước 2: Đọc outline stage

```powershell
.\scripts\train_stage_outline.ps1
```

Script này không train ngay. Nó ghi lại thứ tự stage để tránh chạy sai logic auto-context.

### Bước 3: Sửa đường dẫn trong official train code

Các file cần kiểm tra trước:

```text
official\PumaSubmit\train\train_tissue.py
official\PumaSubmit\train\train_nuclei.py
official\PumaSubmit\train\LoadPumaData.py
official\PumaSubmit\train\utils.py
```

Repo official có nhiều path dạng Linux hoặc ổ `E:`. Cần đổi sang `D:\PUMA` hoặc folder data đã chuẩn bị.

### Bước 4: Train tissue initial models

Sau khi sửa path, chạy từ official train folder:

```powershell
cd D:\PUMA\Related_Works\02_auto_context_puma\official\PumaSubmit\train
python train_tissue.py
```

Kỳ vọng: checkpoint SegFormer/U-Net tissue theo từng fold hoặc từng nhóm primary/metastatic.

### Bước 5: Train nuclei class-map model

```powershell
cd D:\PUMA\Related_Works\02_auto_context_puma\official\PumaSubmit\train
python train_nuclei.py
```

Mô hình trong script official dùng `segmentation_models_pytorch`, chủ yếu U-Net++/U-Net và tissue channel bổ sung.

### Bước 6: Chạy hoặc tích hợp HoVer-NeXt instance segmentation

Official README yêu cầu tải HoVer-NeXt weights và đặt vào:

```text
official\PumaSubmit\Docker\DockerTrack2\checkpoint\train\best_model
```

Phần này dùng để lấy nuclei instance masks, sau đó majority voting với class map.

### Bước 7: Train final tissue refiner

Stage cuối dùng nuclei output làm context channel để refine tissue segmentation. Trong repo official, logic này nằm rải rác ở `train_tissue.py`, inference scripts và post-process trong Docker folder. Trước khi train, cần xác định đúng input channel bổ sung từ nuclei prediction.

### Bước 8: Inference smoke

```powershell
cd D:\PUMA\Related_Works\02_auto_context_puma
.\scripts\run_official_inference_notes.ps1
```

Sau khi đặt weights và sửa path:

```powershell
cd D:\PUMA\Related_Works\02_auto_context_puma\official\PumaSubmit
python inference_offline.py
```

## Chưa Tự Động Hóa

- Sửa toàn bộ hard-coded paths.
- Chuẩn hóa output sang official PUMA JSON.
- Docker submission riêng cho hệ thống này.
- Tách rõ stage 1/2/3/4 thành CLI sạch.

## Gợi Ý Dùng Cho Project Hiện Tại

Không nên chạy paper này ngay như một baseline đầu tiên. Nên dùng nó làm blueprint để nâng pipeline hiện tại:

- Tissue model mạnh hơn.
- Nuclei detector instance segmentation mạnh hơn.
- Tissue-aware nuclei refiner.
- Nuclei-aware tissue refiner.

