# Related Works for PUMA Melanoma Panoptic Pathology Segmentation

Thư mục này gom các paper quan trọng quanh bài toán PUMA: segmentation mô/tissue, detection/classification nhân tế bào/nuclei, auto-context tissue-nuclei, pathology foundation models và phân tích spatial immune biomarkers.

Mục tiêu thực dụng:

- Lưu nguồn paper, repo, ý tưởng chính và mức độ liên quan tới project hiện tại.
- Tạo folder con cho từng hướng nghiên cứu, có script setup/train lại.
- Không tự động tải weights lớn hoặc dataset phụ để tránh đầy ổ. Các script setup có ghi rõ đường dẫn cần tải.

## Folder Map

| Folder | Paper/hướng | Mục tiêu |
| --- | --- | --- |
| `01_cellvitpp_nnunet_puma` | CellViT++ + nnU-Net PUMA solution | Baseline mạnh cho nuclei + tissue, có official repo. |
| `02_auto_context_puma` | Multi-stage auto-context PUMA | Tissue-nuclei co-reasoning: tissue -> nuclei -> refined tissue. |
| `03_foundation_efficient_unet` | Virchow2/foundation features + Efficient-UNet | Tissue segmentation dùng pathology foundation model/frozen features. |
| `04_spatial_immune_outcomes` | PUMA challenge downstream spatial immune outcome analysis | Biến output nuclei/tissue thành spatial biomarkers. |
| `05_hovernet_hovernext_reference` | HoVer-Net / HoVer-NeXt nuclei instance segmentation | Reference cho instance nuclei segmentation mạnh hơn center heatmap. |
| `06_cellvitpp_reference` | CellViT++ framework gốc | Reference trực tiếp cho foundation-model nuclei segmentation/classification. |

## Recommended Order for This Project

1. Chạy `04_spatial_immune_outcomes` trên predictions hiện tại để có error/biomarker analysis nhanh.
2. Dùng `01_cellvitpp_nnunet_puma` làm benchmark cạnh tranh: nnU-Net tissue + CellViT++ nuclei.
3. Dùng `02_auto_context_puma` để nâng novelty: multi-stage tissue-nuclei refinement.
4. Dùng `03_foundation_efficient_unet` để thử tissue model mạnh hơn khi có GPU và quyền truy cập foundation model.

## Reproduction Docs

- `CLONE_STATUS.md`: repo nao da clone, commit nao, co train lai duoc ngay khong, con thieu gi.
- `RUN_ORDER.md`: thu tu chay scripts chi tiet cho tung paper/folder.

## Dataset Assumption

Các script mặc định giả định repo chính ở `D:\PUMA` đã có:

- `data/processed/folds.csv`
- `data/processed/tissue_masks/manifest_with_masks.csv`
- checkpoint/prediction trong `runs/`, `predictions/`, `artifacts/`

## Official source repositories

Các repository upstream công khai được pin bằng Git submodule trong thư mục
`official/`. Sau khi clone repository chính, tải đúng các commit đã audit bằng:

```powershell
git submodule update --init --recursive
```

Không copy checkpoint, logs, cache, local modification hoặc lịch sử `.git`
của upstream vào repository chính.

Nếu chạy từ máy khác, sửa biến `$PUMA_ROOT` trong từng `.ps1`.
