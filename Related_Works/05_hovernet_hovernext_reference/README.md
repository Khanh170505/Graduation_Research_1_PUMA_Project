# 05 - HoVer-Net / HoVer-NeXt Reference

Key papers:

- **HoVer-Net: Simultaneous Segmentation and Classification of Nuclei in Multi-Tissue Histology Images**  
  Source: https://arxiv.org/abs/1812.06499  
  Code: https://github.com/vqdang/hover_net
- **HoVer-NeXt: A Fast Nuclei Segmentation and Classification Pipeline for Next Generation Histopathology**  
  Source: https://proceedings.mlr.press/v250/baumann24a.html

## Vì Sao Quan Trọng

Pipeline nuclei hiện tại trong project là center heatmap detector + crop classifier. Đây là baseline thực dụng nhưng chưa phải instance segmentation mạnh. HoVer-style model là hướng chuẩn hơn:

- Predict nuclear pixel map.
- Predict horizontal/vertical distance maps để tách nuclei dính nhau.
- Predict class/type map hoặc classify instance.

## Cài Official HoVer-Net

```powershell
cd D:\PUMA\Related_Works\05_hovernet_hovernext_reference
.\scripts\setup_hovernet.ps1
```

## Train Adapter Cho PUMA

Không chạy tự động vì cần convert PUMA nuclei polygons sang mask/class maps theo format HoVer-Net. Script `train_hovernet_adapter_notes.ps1` ghi rõ các bước convert cần làm.

Đề xuất thực dụng cho repo hiện tại:

1. Viết converter PUMA GeoJSON -> instance mask + type mask.
2. Train HoVer-Net Track 1 trước.
3. Dùng tissue probability hoặc tissue label làm channel/context thêm cho type branch.
4. So với current detector F1 và nuclei_other recall.

