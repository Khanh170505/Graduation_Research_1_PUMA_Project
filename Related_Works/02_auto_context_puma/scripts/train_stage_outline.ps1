param(
  [string]$OfficialRoot = "D:\PUMA\Related_Works\02_auto_context_puma\official\PumaSubmit",
  [string]$PumaRoot = "D:\PUMA"
)

$ErrorActionPreference = "Stop"

Write-Host "Auto-context retraining outline"
Write-Host "Official root: $OfficialRoot"
Write-Host "PUMA root: $PumaRoot"
Write-Host ""
Write-Host "Stage 1: train image-type classifier primary/metastatic."
Write-Host "Stage 2: train SegFormer tissue models separately for primary/metastatic; train U-Net blood-vessel model."
Write-Host "Stage 3: train U-Net++ nuclei class-map model with tissue segmentation as extra channel; run HoVer-NeXt instance segmentation."
Write-Host "Stage 4: train final SegFormer tissue refiner with nuclei segmentation as extra channel."
Write-Host ""
Write-Host "Practical mapping to current repo:"
Write-Host "  - Replace current scripts/train_tissue.py with SegFormer/Mask2Former-style tissue model."
Write-Host "  - Replace center heatmap detector with HoVer-NeXt or HoVer-Net."
Write-Host "  - Keep current puma_research.refiner as a lightweight ablation baseline."
Write-Host ""
Write-Host "Run official inference smoke after weights are placed:"
Write-Host "  cd $OfficialRoot"
Write-Host "  python inference_offline.py"

