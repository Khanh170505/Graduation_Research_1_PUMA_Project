param(
  [string]$RepoUrl = "https://github.com/TIO-IKIM/CellViT-plus-plus.git"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$official = Join-Path $root "official"
$target = Join-Path $official "CellViT-plus-plus"
New-Item -ItemType Directory -Force -Path $official | Out-Null

if (Test-Path -LiteralPath $target) {
  Write-Host "CellViT++ repo already exists: $target"
} else {
  git clone --depth 1 $RepoUrl $target
}

Write-Host "Next: follow official installation instructions in $target\README.md"

