param(
  [string]$OfficialRoot = "D:\PUMA\Related_Works\02_auto_context_puma\official\PumaSubmit"
)

$ErrorActionPreference = "Stop"

Write-Host "Official repo inference notes:"
Write-Host "1. Download model weights from the HuggingFace link in official README."
Write-Host "2. Put weights under Docker/DockerTrack2/inference/ as requested."
Write-Host "3. Download HoVer-NeXt weights from Zenodo 13881999 and place best_model under Docker/DockerTrack2/checkpoint/train/."
Write-Host "4. Edit image/prediction paths inside inference_offline.py."
Write-Host "5. Run:"
Write-Host "   cd $OfficialRoot"
Write-Host "   python inference_offline.py"

