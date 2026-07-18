$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path

& (Join-Path $root "01_cellvitpp_nnunet_puma\scripts\setup_official.ps1")
& (Join-Path $root "02_auto_context_puma\scripts\setup_official.ps1")
& (Join-Path $root "05_hovernet_hovernext_reference\scripts\setup_hovernet.ps1")
& (Join-Path $root "06_cellvitpp_reference\scripts\setup_cellvitpp.ps1")

Write-Host "Official repositories have been cloned or were already present."

