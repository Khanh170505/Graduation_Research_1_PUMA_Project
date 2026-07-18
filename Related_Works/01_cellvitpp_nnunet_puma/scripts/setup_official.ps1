param(
  [string]$RepoUrl = "https://github.com/TIO-IKIM/PUMA.git"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$official = Join-Path $root "official"
$target = Join-Path $official "PUMA"
New-Item -ItemType Directory -Force -Path $official | Out-Null

if (Test-Path -LiteralPath $target) {
  Write-Host "Official repo already exists: $target"
} else {
  git clone --depth 1 $RepoUrl $target
}

Write-Host "Next: read $target\README.md and download required checkpoints manually."

