param(
  [string]$RepoUrl = "https://github.com/NimaTorbati/PumaSubmit.git"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$official = Join-Path $root "official"
$target = Join-Path $official "PumaSubmit"
New-Item -ItemType Directory -Force -Path $official | Out-Null

if (Test-Path -LiteralPath $target) {
  Write-Host "Official repo already exists: $target"
} else {
  git clone --depth 1 $RepoUrl $target
}

Write-Host "Next: inspect $target\README.md, $target\train, and $target\inference_offline.py."

