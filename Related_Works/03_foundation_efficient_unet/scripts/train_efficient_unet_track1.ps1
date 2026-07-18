param(
  [string]$PumaRoot = "D:\PUMA",
  [int]$Fold = 0,
  [int]$Epochs = 30,
  [int]$ImageSize = 512,
  [int]$BatchSize = 2,
  [string]$Encoder = "efficientnet-b0",
  [string]$RunDir = "runs\tissue_efficient_unet"
)

$ErrorActionPreference = "Stop"
Push-Location $PumaRoot
.\.venv\Scripts\python.exe scripts\train_tissue.py `
  --config configs\minimum_baseline.yaml `
  --fold $Fold `
  --epochs $Epochs `
  --image-size $ImageSize `
  --batch-size $BatchSize `
  --model unet `
  --encoder $Encoder `
  --run-dir $RunDir
Pop-Location

