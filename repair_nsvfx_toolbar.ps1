param([string]$NukeRoot)
$ErrorActionPreference = 'Stop'
if (-not $NukeRoot) { $NukeRoot = Join-Path $env:USERPROFILE '.nuke' }
$link = Join-Path $NukeRoot 'NSVFX-Network-roto'
$settings = Join-Path $link 'server.json'
if (-not (Test-Path -LiteralPath $settings -PathType Leaf)) {
    throw ('Network installation not found for this Windows user: ' + $link + '. Run INSTALL_NSVFX_NETWORK.cmd as the user who runs Nuke.')
}
$config = Get-Content -Raw -LiteralPath $settings | ConvertFrom-Json
if (-not (Test-Path -LiteralPath (Join-Path $config.server_root 'menu.py') -PathType Leaf)) {
    throw 'The configured server package is unavailable. Check the network connection.'
}
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'network_menu.py') -Destination (Join-Path $link 'menu.py') -Force
Write-Output ('Toolbar loader updated: ' + (Join-Path $link 'menu.py'))
Write-Output ('Startup log: ' + (Join-Path $link 'network_status.log'))
Write-Output 'Save your work, close Nuke completely, then reopen it. No runtime/model checks or copies were needed.'
