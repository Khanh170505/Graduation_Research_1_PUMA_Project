# Clone Status and Training Readiness

Ngay kiem tra: 2026-06-21.

File nay ghi lai source code da clone, commit snapshot, entrypoint train/inference that trong tung folder, va phan con thieu truoc khi train lai.

| Folder | Source code | Commit | Train lai duoc ngay? | Thieu truoc khi train |
| --- | --- | --- | --- | --- |
| `01_cellvitpp_nnunet_puma` | `official/PUMA` tu `https://github.com/TIO-IKIM/PUMA.git` | `0fcc722` | Co, neu da chuan bi data/weights theo format official | nnU-Net dataset 998, NSCLC pretrain dataset/checkpoint neu tai lap day du, CellViT-SAM-H checkpoint, CellViT++ formatted nuclei dataset |
| `02_auto_context_puma` | `official/PumaSubmit` tu `https://github.com/NimaTorbati/PumaSubmit.git` | `57cc252` | Chua chay truc tiep tren Windows neu chua sua path | Weights HuggingFace, HoVer-NeXt weights, sua hard-coded Linux/o E paths trong `train/*.py` va `inference_offline.py` |
| `03_foundation_efficient_unet` | Khong thay public official repo on dinh cho paper Springer/foundation | N/A | Co baseline adapter noi bo | Neu muon giong paper: can access Virchow2/alternative foundation model va code fusion decoder day du |
| `04_spatial_immune_outcomes` | Khong thay repo train chinh thuc; paper dung output top PUMA algorithms de phan tich downstream | N/A | Co script feature extraction noi bo, khong can train segmentation | Clinical CSV neu muon chay survival/outcome model |
| `05_hovernet_hovernext_reference` | `official/hover_net` tu `https://github.com/vqdang/hover_net.git` | `67e2ce5` | Co official train script, nhung can converter PUMA -> HoVer-Net patches | Converter GeoJSON nuclei -> instance/type masks, chinh `config.py`, pretrained Preact-ResNet50 neu dung |
| `06_cellvitpp_reference` | `official/CellViT-plus-plus` tu `https://github.com/TIO-IKIM/CellViT-plus-plus.git` | `463c5c4` | Co official classifier-head train script | CellViT checkpoint, PUMA nuclei dataset theo format CellViT++, chinh YAML paths |

## Ket Luan Kiem Tra

- Da clone du cac repo official tim thay cho hai paper PUMA truc tiep: CellViT++ + nnU-Net va Multi-stage Auto-context.
- Da clone hai repo reference quan trong cho nuclei: HoVer-Net va CellViT++ framework goc.
- Paper foundation Efficient-UNet/Springer hien khong co repo public ro rang trong ket qua tim kiem; folder `03` la implementation adapter thuc dung dua tren y tuong paper.
- Paper spatial immune outcomes la phan tich downstream, khong phai repo train segmentation; folder `04` tao feature table tu predictions hien tai.
- Khong tai checkpoint/model weights lon de tranh day o; tat ca weights can tai thu cong theo README official.

