param(
  [string]$CellVitRoot = "D:\PUMA\Related_Works\06_cellvitpp_reference\official\CellViT-plus-plus",
  [string]$Config = "D:\PUMA\Related_Works\01_cellvitpp_nnunet_puma\official\PUMA\cellvitpp-train\track-1\training-configuration.yaml"
)

$ErrorActionPreference = "Stop"

Write-Host "Before running, adapt this config to local dataset/checkpoint paths:"
Write-Host "  $Config"
Write-Host ""
Write-Host "Training command:"
Write-Host "  cd $CellVitRoot"
Write-Host "  python cellvit/train_cell_classifier_head.py --config `"$Config`""

