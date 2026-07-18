# 02 - Multi-Stage Auto-Context PUMA

Paper: **A Multi-Stage Auto-Context Deep Learning Framework for Tissue and Nuclei Segmentation and Classification in H&E-Stained Histological Images of Advanced Melanoma**  
Source: https://arxiv.org/abs/2503.23958  
Official code: https://github.com/NimaTorbati/PumaSubmit

## Ý Tưởng Chính

Pipeline gồm 4 stage:

1. Classifier phân biệt primary/metastatic image type.
2. Initial tissue segmentation bằng SegFormer, thêm U-Net riêng cho blood vessel.
3. Nuclei segmentation/classification: U-Net++ class map dùng tissue segmentation làm input channel, HoVer-NeXt cho instance masks.
4. Final tissue segmentation refined bằng nuclei output như context channel.

## Vì Sao Quan Trọng Cho Project Hiện Tại

Đây là hướng gần nhất với novelty ta đang xây: **tissue-nuclei co-reasoning / auto-context**. Project hiện tại đã có phiên bản nhẹ hơn: tissue prior + graph refiner. Paper này là mục tiêu nâng cấp full system.

## Cài Đặt

```powershell
cd D:\PUMA\Related_Works\02_auto_context_puma
.\scripts\setup_official.ps1
```

## Train Lại / Tái Lập

Repo official có nhiều stage và phụ thuộc weights ngoài. Script `train_stage_outline.ps1` ghi lại thứ tự stage cần chạy và nơi cần thay đường dẫn.

```powershell
.\scripts\train_stage_outline.ps1
```

