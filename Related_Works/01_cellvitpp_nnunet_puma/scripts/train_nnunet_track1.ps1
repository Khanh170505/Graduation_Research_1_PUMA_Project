param(
  [string]$PumaRoot = "D:\PUMA",
  [string]$OfficialRoot = "D:\PUMA\Related_Works\01_cellvitpp_nnunet_puma\official\PUMA",
  [string]$NnUNetRaw = "D:\PUMA\Related_Works\01_cellvitpp_nnunet_puma\data_prepared\nnUNet_raw",
  [string]$NnUNetPreprocessed = "D:\PUMA\Related_Works\01_cellvitpp_nnunet_puma\data_prepared\nnUNet_preprocessed",
  [string]$NnUNetResults = "D:\PUMA\Related_Works\01_cellvitpp_nnunet_puma\outputs\nnUNet_results",
  [string]$PretrainedCheckpoint = ""
)

$ErrorActionPreference = "Stop"
$env:nnUNet_raw = $NnUNetRaw
$env:nnUNet_preprocessed = $NnUNetPreprocessed
$env:nnUNet_results = $NnUNetResults

Write-Host "Install official adapted nnU-Net first:"
Write-Host "  cd $OfficialRoot\nnunet-train\nnUNet"
Write-Host "  python -m pip install -e ."
Write-Host ""
Write-Host "Expected dataset id from official instructions: Dataset998_PUMA / 998."
Write-Host "Plan and preprocess:"
Write-Host "  nnUNetv2_plan_and_preprocess -d 998"
Write-Host ""
if ($PretrainedCheckpoint) {
  Write-Host "Fine-tune with pretrained NSCLC checkpoint:"
  Write-Host "  nnUNetv2_train 998 2d 0 -pretrained_weights `"$PretrainedCheckpoint`""
} else {
  Write-Host "No pretrained checkpoint passed. Baseline fine-tune/train command:"
  Write-Host "  nnUNetv2_train 998 2d 0"
}

