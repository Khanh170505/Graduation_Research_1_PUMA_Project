param(
  [string]$OfficialRoot = "D:\PUMA\Related_Works\01_cellvitpp_nnunet_puma\official\PUMA",
  [string]$CellVitRoot = "D:\PUMA\Related_Works\01_cellvitpp_nnunet_puma\official\PUMA\cellvitpp-train",
  [string]$CellVitSource = "D:\PUMA\Related_Works\01_cellvitpp_nnunet_puma\official\PUMA\cellvitpp-train\CellViT-plus-plus",
  [string]$Config = "D:\PUMA\Related_Works\01_cellvitpp_nnunet_puma\official\PUMA\cellvitpp-train\track-1\training-configuration.yaml"
)

$ErrorActionPreference = "Stop"

Write-Host "Install CellViT++ dependencies according to official repo first."
Write-Host "Then adapt dataset/model paths inside:"
Write-Host "  $Config"
Write-Host ""
Write-Host "Training command:"
Write-Host "  cd $CellVitSource"
Write-Host "  python3 cellvit/train_cell_classifier_head.py --config `"$Config`""
