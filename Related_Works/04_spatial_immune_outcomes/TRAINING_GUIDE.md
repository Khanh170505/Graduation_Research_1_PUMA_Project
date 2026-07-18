# Hướng Dẫn Chạy Lại: Spatial Immune Outcome Analysis

Paper tham chiếu: Associations between spatial distribution of immune cell subsets and clinical outcomes in patients with advanced melanoma treated with immune checkpoint inhibitors: results from the PUMA challenge.

Lưu ý: folder này không train segmentation model. Paper dùng predictions từ PUMA algorithms để tạo spatial biomarkers và phân tích liên hệ với clinical outcomes.

## Mục Tiêu Kỹ Thuật

Input:

- Nuclei predictions: tọa độ, class, confidence.
- Tissue predictions: mask tissue per ROI.
- Clinical CSV nếu có.

Output:

- Bảng spatial features per ROI/sample.
- Optional survival/outcome analysis nếu có clinical labels.

## Scripts Trong Folder

| Script | Vai trò |
| --- | --- |
| `scripts/compute_spatial_features.py` | Tính biomarker từ nuclei/tissue predictions. |
| `scripts/fit_survival_models.py` | Fit Cox/logistic-style survival/outcome model nếu có clinical CSV. |

## Chuẩn Bị Trước Khi Chạy

1. Đã có nuclei predictions, ví dụ `predictions/nuclei_detector/track_1/fold_0`.
2. Đã có tissue predictions, ví dụ `predictions/tissue/fold_0`.
3. Nếu phân tích outcome: cần clinical CSV có `sample_id`, time column và event column.

## Thứ Tự Chạy

### Bước 1: Tạo spatial feature table

```powershell
cd D:\PUMA
.\.venv\Scripts\python.exe Related_Works\04_spatial_immune_outcomes\scripts\compute_spatial_features.py `
  --nuclei-dir predictions\nuclei_detector\track_1\fold_0 `
  --tissue-dir predictions\tissue\fold_0 `
  --output-csv Related_Works\04_spatial_immune_outcomes\outputs\fold0_spatial_features.csv `
  --pixel-size-um 0.25
```

Các feature chính:

- Số lượng nuclei từng class.
- Tumor/lymphocyte/other density.
- Lymphocyte-tumor ratio.
- Lymphocyte trong vùng tumor.
- Nearest-neighbor distance giữa lymphocyte và tumor.
- Fraction lymphocytes gần tumor trong các bán kính 20/50/100 microns.

### Bước 2: Kiểm tra output CSV

```powershell
cd D:\PUMA
python -c "import pandas as pd; df=pd.read_csv('Related_Works/04_spatial_immune_outcomes/outputs/fold0_spatial_features.csv'); print(df.shape); print(df.head())"
```

### Bước 3: Fit outcome/survival model nếu có clinical data

```powershell
cd D:\PUMA
.\.venv\Scripts\python.exe Related_Works\04_spatial_immune_outcomes\scripts\fit_survival_models.py `
  --features Related_Works\04_spatial_immune_outcomes\outputs\fold0_spatial_features.csv `
  --clinical clinical.csv `
  --id-col sample_id `
  --time-col os_months `
  --event-col os_event `
  --output-dir Related_Works\04_spatial_immune_outcomes\outputs\survival
```

## Output Cần Kỳ Vọng

- `outputs/fold0_spatial_features.csv`: bảng feature per ROI/sample.
- `outputs/survival`: report/model outputs nếu có clinical CSV.

## Không Có Bước Train Segmentation

Folder này dùng sau khi đã có model predictions. Nó phù hợp cho:

- Phân tích lỗi.
- Viết paper.
- So sánh biological plausibility của model.
- Tạo downstream biomarker analysis.

