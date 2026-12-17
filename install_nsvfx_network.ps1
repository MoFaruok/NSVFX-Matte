param([string]$NukeRoot, [string]$CacheRoot)
$ErrorActionPreference = 'Stop'
if (-not $NukeRoot) { $NukeRoot = Join-Path $env:USERPROFILE '.nuke' }
$package = [IO.Path]::GetFullPath($PSScriptRoot)
# Store the share itself, not this workstation's drive letter.
if ($package -match '^([A-Za-z]):\\') {
    $mapped = Get-PSDrive -Name $Matches[1] -ErrorAction SilentlyContinue
    if ($mapped -and $mapped.DisplayRoot) {
        $package = Join-Path $mapped.DisplayRoot $package.Substring(3)
    }
}
foreach ($relative in @('runtime\python.exe', 'menu.py', 'nsvfx_nuke.py', 'network_bootstrap.py', 'network_menu.py', 'setup_nsvfx.ps1')) {
    if (-not (Test-Path -LiteralPath (Join-Path $package $relative) -PathType Leaf)) {
        throw ('Network package is incomplete: ' + $relative)
    }
}
$config = Get-Content -Raw -LiteralPath (Join-Path $package 'machine_config.json') | ConvertFrom-Json
$toolId = if ($config.tool_id) { [string]$config.tool_id } else { 'roto' }
if ($toolId -notmatch '^[a-z0-9_-]+$') { throw 'Invalid NSVFX tool_id.' }
if (-not $CacheRoot) { $CacheRoot = Join-Path $package 'cache_network' }
$link = Join-Path $NukeRoot ('NSVFX-Network-' + $toolId)
New-Item -ItemType Directory -Path $link -Force | Out-Null
Copy-Item -LiteralPath (Join-Path $package 'network_bootstrap.py') -Destination (Join-Path $link 'init.py') -Force
Copy-Item -LiteralPath (Join-Path $package 'network_menu.py') -Destination (Join-Path $link 'menu.py') -Force
$settings = @{server_root=$package; cache_root=[IO.Path]::GetFullPath($CacheRoot); tool_id=$toolId}
[IO.File]::WriteAllText((Join-Path $link 'server.json'), ($settings | ConvertTo-Json), (New-Object Text.UTF8Encoding($false)))
Write-Output 'Checking the shared runtime, GPU and models. No model files are copied.'
& powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File (Join-Path $package 'setup_nsvfx.ps1') -Install -NukeRoot $NukeRoot -RegistrationPath $link
if ($LASTEXITCODE -ne 0) { throw 'Network engine check failed; Nuke was not registered. See the check above.' }
$bytes = (Get-ChildItem -LiteralPath $link -File | Measure-Object Length -Sum).Sum
Write-Output ('NETWORK INSTALL COMPLETE. Local link: ' + $link)
Write-Output ('Local link size: ' + $bytes + ' bytes. Runtime and models remain on the share.')
Write-Output ('Nuke startup log: ' + (Join-Path $link 'network_status.log'))
Write-Output 'Restart Nuke. The server share must be accessible whenever NSVFX is used.'
