# 04 - Spatial Immune Outcome Analysis

Paper: **Associations between spatial distribution of immune cell subsets and clinical outcomes in patients with advanced melanoma treated with immune checkpoint inhibitors: results from the PUMA challenge**  
Source: https://www.medrxiv.org/content/10.64898/2026.03.09.26347935v1

## Ý Tưởng Chính

Paper dùng top-ranked PUMA algorithms để chạy trên metastatic WSIs của cohort ICI, sau đó biến nuclei/tissue predictions thành spatial immune features và liên hệ với clinical outcomes.

Folder này không cần train segmentation model mới. Nó biến predictions hiện tại thành biomarker table:

- Counts/densities của tumor, lymphocyte, other nuclei.
- Lymphocyte/tumor ratio.
- Lymphocyte trong tumor region.
- Nearest-neighbor tumor-lymphocyte distances.
- Fraction lymphocytes gần tumor trong bán kính 20/50/100 microns.

## Chạy Feature Extraction Trên Predictions Hiện Tại

```powershell
cd D:\PUMA
.\.venv\Scripts\python.exe Related_Works\04_spatial_immune_outcomes\scripts\compute_spatial_features.py `
  --nuclei-dir predictions\nuclei_detector\track_1\fold_0 `
  --tissue-dir predictions\tissue\fold_0 `
  --output-csv Related_Works\04_spatial_immune_outcomes\outputs\fold0_spatial_features.csv `
  --pixel-size-um 0.25
```

Nếu bạn dùng output Docker single-image, cũng có thể trỏ `--nuclei-dir` và `--tissue-dir` vào folder `/output` tương ứng.

## Fit Survival/Outcome Model Nếu Có Clinical CSV

```powershell
.\.venv\Scripts\python.exe Related_Works\04_spatial_immune_outcomes\scripts\fit_survival_models.py `
  --features Related_Works\04_spatial_immune_outcomes\outputs\fold0_spatial_features.csv `
  --clinical clinical.csv `
  --id-col sample_id `
  --time-col os_months `
  --event-col os_event `
  --output-dir Related_Works\04_spatial_immune_outcomes\outputs\survival
```

Nếu chưa có clinical labels, chỉ dùng feature CSV để phân tích lỗi/biomarker exploratory.

