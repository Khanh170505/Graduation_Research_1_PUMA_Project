# Recommended Run Order for Related Works

Chay cac lenh ben duoi tu PowerShell. Mac dinh project chinh o `D:\PUMA`.

## 0. Clone hoac Refresh Official Repos

```powershell
cd D:\PUMA\Related_Works
.\setup_official_repos.ps1
```

Script nay clone hoac bo qua neu repo da ton tai:

- `01_cellvitpp_nnunet_puma\official\PUMA`
- `02_auto_context_puma\official\PumaSubmit`
- `05_hovernet_hovernext_reference\official\hover_net`
- `06_cellvitpp_reference\official\CellViT-plus-plus`

## 1. CellViT++ + nnU-Net PUMA Official Baseline

Muc tieu: benchmark canh tranh nhat de thay baseline tissue/nuclei hien tai.

Thu tu chay:

1. Setup source:

```powershell
cd D:\PUMA\Related_Works\01_cellvitpp_nnunet_puma
.\scripts\setup_official.ps1
```

2. Chuan bi nnU-Net tissue data:

- Convert PUMA tissue masks sang nnU-Net `Dataset998_PUMA` hoac theo ten dataset official yeu cau.
- Neu tai lap paper day du, tai NSCLC pretraining dataset tu Zenodo official va preprocess dataset 999.

3. Xem lenh train nnU-Net:

```powershell
.\scripts\train_nnunet_track1.ps1
```

Script nay khong tu chay train dai; no set/hien thi env `nnUNet_raw`, `nnUNet_preprocessed`, `nnUNet_results` va lenh:

```powershell
cd D:\PUMA\Related_Works\01_cellvitpp_nnunet_puma\official\PUMA\nnunet-train\nnUNet
python -m pip install -e .
nnUNetv2_plan_and_preprocess -d 998
nnUNetv2_train 998 2d 0
```

Neu co pretrained NSCLC checkpoint, truyen:

```powershell
.\scripts\train_nnunet_track1.ps1 -PretrainedCheckpoint "D:\path\checkpoint_best.pth"
```

4. Chuan bi CellViT++ nuclei data:

- Tai `CellViT-SAM-H-x40-AMP.pth`.
- Tai hoac tu convert PUMA nuclei sang CellViT++ formatted dataset.
- Sua paths trong `official\PUMA\cellvitpp-train\track-1\training-configuration.yaml`.

5. Xem lenh train CellViT++ classifier head:

```powershell
.\scripts\train_cellvitpp_track1.ps1
```

Lenh thuc te sau khi chinh YAML:

```powershell
cd D:\PUMA\Related_Works\01_cellvitpp_nnunet_puma\official\PUMA\cellvitpp-train\CellViT-plus-plus
python cellvit\train_cell_classifier_head.py --config D:\PUMA\Related_Works\01_cellvitpp_nnunet_puma\official\PUMA\cellvitpp-train\track-1\training-configuration.yaml
```

6. Build Docker submission khi da co weights:

```powershell
.\scripts\build_submission.ps1
```

## 2. Multi-Stage Auto-Context PUMA

Muc tieu: hoc kien truc tissue-nuclei co-reasoning, khong nen coi la chay ngay mot phat tren Windows vi repo hard-code nhieu path.

Thu tu chay:

```powershell
cd D:\PUMA\Related_Works\02_auto_context_puma
.\scripts\setup_official.ps1
.\scripts\train_stage_outline.ps1
```

Y nghia scripts:

- `setup_official.ps1`: clone `NimaTorbati/PumaSubmit`.
- `train_stage_outline.ps1`: in ra thu tu stage can tai lap:
  1. primary/metastatic classifier.
  2. SegFormer tissue primary/metastatic + U-Net blood vessel.
  3. U-Net++ nuclei class map + HoVer-NeXt instance masks.
  4. final tissue refiner dung nuclei context.
- `run_official_inference_notes.ps1`: checklist inference sau khi tai weights.

Neu muon chay inference official:

```powershell
.\scripts\run_official_inference_notes.ps1
```

Sau do sua paths trong:

```text
official\PumaSubmit\inference_offline.py
```

## 3. Foundation Features + Efficient-UNet Adapter

Muc tieu: mo phong huong Virchow2/foundation features bang baseline chay duoc trong repo hien tai.

Thu tu chay:

```powershell
cd D:\PUMA\Related_Works\03_foundation_efficient_unet
.\scripts\train_efficient_unet_track1.ps1
```

Script nay goi lai trainer chinh cua project:

```powershell
cd D:\PUMA
.\.venv\Scripts\python.exe scripts\train_tissue.py --config configs\minimum_baseline.yaml --fold 0 --epochs 30 --image-size 512 --batch-size 2 --model unet --encoder efficientnet-b0 --run-dir runs\tissue_efficient_unet
```

Neu muon chuan bi foundation embeddings:

```powershell
cd D:\PUMA
.\.venv\Scripts\python.exe Related_Works\03_foundation_efficient_unet\scripts\export_tiles_for_foundation_features.py `
  --manifest data\processed\tissue_masks\manifest_with_masks.csv `
  --output-dir Related_Works\03_foundation_efficient_unet\data_prepared\tiles `
  --tile-size 512 `
  --stride 512
```

Sau do doc:

```powershell
cd D:\PUMA\Related_Works\03_foundation_efficient_unet
.\scripts\train_foundation_feature_tissue.ps1
```

## 4. Spatial Immune Outcome Features

Muc tieu: lay predictions hien tai bien thanh biomarker table; khong train segmentation.

Thu tu chay:

```powershell
cd D:\PUMA
.\.venv\Scripts\python.exe Related_Works\04_spatial_immune_outcomes\scripts\compute_spatial_features.py `
  --nuclei-dir predictions\nuclei_detector\track_1\fold_0 `
  --tissue-dir predictions\tissue\fold_0 `
  --output-csv Related_Works\04_spatial_immune_outcomes\outputs\fold0_spatial_features.csv `
  --pixel-size-um 0.25
```

Neu co clinical CSV:

```powershell
.\.venv\Scripts\python.exe Related_Works\04_spatial_immune_outcomes\scripts\fit_survival_models.py `
  --features Related_Works\04_spatial_immune_outcomes\outputs\fold0_spatial_features.csv `
  --clinical clinical.csv `
  --id-col sample_id `
  --time-col os_months `
  --event-col os_event `
  --output-dir Related_Works\04_spatial_immune_outcomes\outputs\survival
```

## 5. HoVer-Net Reference

Muc tieu: thay center heatmap detector bang instance segmentation chuan hon.

Thu tu chay:

```powershell
cd D:\PUMA\Related_Works\05_hovernet_hovernext_reference
.\scripts\setup_hovernet.ps1
.\scripts\train_hovernet_adapter_notes.ps1
```

Y nghia:

- `setup_hovernet.ps1`: clone official HoVer-Net.
- `train_hovernet_adapter_notes.ps1`: checklist cac buoc con thieu truoc train.

Chua nen chay train ngay neu chua co converter. Can lam truoc:

1. Convert PUMA nuclei GeoJSON thanh `.npy` patch co channel `[RGB, inst, type]`.
2. Sua `official\hover_net\config.py`: `dataset_name`, `train_dir_list`, `log_dir`, `nr_types`.
3. Kiem tra data:

```powershell
cd D:\PUMA\Related_Works\05_hovernet_hovernext_reference\official\hover_net
python run_train.py --view='train'
```

4. Train:

```powershell
python run_train.py --gpu='0'
```

## 6. CellViT++ Framework Reference

Muc tieu: dung CellViT++ goc de train classifier head hoac thu checkpoint khac.

Thu tu chay:

```powershell
cd D:\PUMA\Related_Works\06_cellvitpp_reference
.\scripts\setup_cellvitpp.ps1
.\scripts\train_classifier_head_track1.ps1
```

Script `train_classifier_head_track1.ps1` in command chay tu source CellViT++ goc:

```powershell
cd D:\PUMA\Related_Works\06_cellvitpp_reference\official\CellViT-plus-plus
python cellvit\train_cell_classifier_head.py --config D:\PUMA\Related_Works\01_cellvitpp_nnunet_puma\official\PUMA\cellvitpp-train\track-1\training-configuration.yaml
```

Truoc khi chay that, phai sua YAML:

- `dataset_path`
- `train_filelist`
- `val_filelist`
- `cellvit_path`
- `log_dir`
- `wandb_dir`

## Lo Trinh Thuc Dung Cho Muc Tieu Thi Dau

1. Chay `01` de co benchmark manh: nnU-Net tissue + CellViT++ nuclei.
2. Dung `02` lam blueprint nang he thong hien tai thanh auto-context/refinement nhieu stage.
3. Dung `05` hoac `06` de thay detector hien tai neu nuclei F1 bi gioi han boi center heatmap.
4. Dung `03` cho tissue-only leaderboard boost neu co GPU/access foundation model.
5. Dung `04` cho phan tich loi/paper, khong phai submission chinh.

