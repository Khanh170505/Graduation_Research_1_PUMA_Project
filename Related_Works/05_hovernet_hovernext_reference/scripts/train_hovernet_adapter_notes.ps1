param(
  [string]$PumaRoot = "D:\PUMA",
  [string]$HoverNetRoot = "D:\PUMA\Related_Works\05_hovernet_hovernext_reference\official\hover_net"
)

$ErrorActionPreference = "Stop"

Write-Host "HoVer-Net PUMA adapter plan"
Write-Host ""
Write-Host "1. Convert each PUMA nuclei GeoJSON to:"
Write-Host "   - instance id mask"
Write-Host "   - type/class mask: tumor, lymphocyte, other for Track 1"
Write-Host "   - optional tissue-context channel from tissue mask"
Write-Host ""
Write-Host "2. Train HoVer-Net using official repo:"
Write-Host "   cd $HoverNetRoot"
Write-Host "   Edit config.py: dataset_name, train_dir_list, log_dir, nr_types."
Write-Host "   python run_train.py --view='train'"
Write-Host "   python run_train.py --gpu='0'"
Write-Host ""
Write-Host "3. Export predictions to PUMA Multiple polygons JSON."
Write-Host "4. Evaluate with D:\PUMA\scripts\evaluate_nuclei_detection_fold.py."
