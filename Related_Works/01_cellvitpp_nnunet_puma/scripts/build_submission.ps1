param(
  [string]$OfficialRoot = "D:\PUMA\Related_Works\01_cellvitpp_nnunet_puma\official\PUMA",
  [string]$Tag = "puma-cellvitpp-nnunet-track1"
)

$ErrorActionPreference = "Stop"
$trackRoot = Join-Path $OfficialRoot "Track-1-Submission"
if (-not (Test-Path -LiteralPath $trackRoot)) {
  throw "Missing official Track-1-Submission folder. Run setup_official.ps1 first."
}

Write-Host "Before build, place weights exactly as official README requires:"
Write-Host "  nnUNet checkpoint under Track-1-Submission\nnunet-inference\weights\..."
Write-Host "  CellViT++ checkpoints under Track-1-Submission\cellvit-inference\checkpoint\"
Push-Location $trackRoot
docker build -t $Tag .
docker save $Tag | gzip -c > "$Tag.tar.gz"
Pop-Location

