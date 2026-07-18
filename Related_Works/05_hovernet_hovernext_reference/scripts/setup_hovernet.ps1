param(
  [string]$RepoUrl = "https://github.com/vqdang/hover_net.git"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$official = Join-Path $root "official"
$target = Join-Path $official "hover_net"
New-Item -ItemType Directory -Force -Path $official | Out-Null

if (Test-Path -LiteralPath $target) {
  Write-Host "HoVer-Net repo already exists: $target"
} else {
  git clone --depth 1 $RepoUrl $target
}

Write-Host "Next: create PUMA converter for instance/type masks before training."

