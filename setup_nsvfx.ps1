param([switch]$CheckOnly, [switch]$Install, [switch]$Uninstall, [string]$NukeRoot, [string]$RegistrationPath)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
$package = $PSScriptRoot
$registrationRoot = if ($RegistrationPath) { [IO.Path]::GetFullPath($RegistrationPath) } else { $package }
if ($RegistrationPath -and -not (Test-Path -LiteralPath $registrationRoot -PathType Container)) { throw 'Registration folder is missing.' }
if (-not $NukeRoot) { $NukeRoot = Join-Path $env:USERPROFILE '.nuke' }
$configPath = Join-Path $package 'machine_config.json'
$config = @{}
if (Test-Path -LiteralPath $configPath) {
    $object = Get-Content -LiteralPath $configPath -Raw | ConvertFrom-Json
    $object.PSObject.Properties | ForEach-Object { $config[$_.Name] = $_.Value }
}
$python = ''
$toolId = if ($config['tool_id']) { [string]$config['tool_id'] } else { 'roto' }
if ($toolId -notmatch '^[a-z0-9_-]+$') { throw 'Invalid NSVFX tool_id in machine_config.json' }
$beginMarker = '# BEGIN NSVFX PORTABLE ' + $toolId
$endMarker = '# END NSVFX PORTABLE ' + $toolId
$registrationPattern = '(?ms)^' + [regex]::Escape($beginMarker) + '\r?\n.*?^' + [regex]::Escape($endMarker) + '\r?\n?'
function Remove-ToolRegistration([string]$Text) {
    $result = [regex]::Replace($Text, $registrationPattern, '')
    if ($toolId -eq 'roto') {
        $result = [regex]::Replace($result, '(?ms)^# BEGIN NSVFX PORTABLE\r?\n.*?^# END NSVFX PORTABLE\r?\n?', '')
    }
    return $result
}
foreach ($candidate in @((Join-Path $package 'runtime\python.exe'), $env:NSVFX_PYTHON, $config['python_exe'], 'C:\pinokio\api\comfy.git\app\env\Scripts\python.exe')) {
    if ($candidate) {
        $candidate = $candidate.Replace('@PACKAGE@', $package)
        if (Test-Path -LiteralPath $candidate -PathType Leaf) { $python = $candidate; break }
    }
}
$models = Join-Path $package 'models'
if (-not (Test-Path -LiteralPath $models)) {
    if ($config['models_root']) { $models = $config['models_root'].Replace('@PACKAGE@', $package) }
}

function Save-Config([string]$PythonPath, [string]$ModelsPath) {
    if (-not (Test-Path -LiteralPath $PythonPath -PathType Leaf)) { throw 'Select a valid AI Python executable first.' }
    if (-not (Test-Path -LiteralPath $ModelsPath -PathType Container)) { throw 'Select the folder containing your existing models.' }
    $config['python_exe'] = $PythonPath
    if ([IO.Path]::GetFullPath($PythonPath) -eq [IO.Path]::GetFullPath((Join-Path $package 'runtime\python.exe'))) { $config['python_exe'] = '@PACKAGE@/runtime/python.exe' }
    $config['models_root'] = $ModelsPath
    if ([IO.Path]::GetFullPath($ModelsPath) -eq [IO.Path]::GetFullPath((Join-Path $package 'models'))) { $config['models_root'] = '@PACKAGE@/models' }
    if (-not $config['cache_root']) { $config['cache_root'] = '@PACKAGE@/cache' }
    [IO.File]::WriteAllText($configPath, ($config | ConvertTo-Json -Depth 10), (New-Object Text.UTF8Encoding($false)))
}

function Test-Engine([string]$PythonPath) {
    $reportPath = Join-Path ([IO.Path]::GetTempPath()) ('nsvfx-check-' + [guid]::NewGuid().ToString() + '.json')
    $savedEnv = @{}
    try {
        # A different workstation's ComfyUI/Python overrides must not leak into this bundle.
        if ($config['portable']) {
            Get-ChildItem Env: | Where-Object { $_.Name -match '^(PYTHON|NSVFX_)' } | ForEach-Object {
                $savedEnv[$_.Name] = $_.Value
                [Environment]::SetEnvironmentVariable($_.Name, $null, 'Process')
            }
        }
        $commandArgs = @((Join-Path $package 'nsvfx_doctor.py'), '--output', $reportPath)
        $previous = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        $messages = & $PythonPath @commandArgs 2>&1 | Out-String
        $engineExit = $LASTEXITCODE
        $ErrorActionPreference = $previous
        if (-not (Test-Path -LiteralPath $reportPath)) { throw "AI engine did not return a report.`r`n$messages" }
        $result = Get-Content -LiteralPath $reportPath -Raw | ConvertFrom-Json
        if ($engineExit -ne 0) { $result.ok = $false }
        return $result
    } finally {
        foreach ($entry in $savedEnv.GetEnumerator()) { [Environment]::SetEnvironmentVariable($entry.Key, $entry.Value, 'Process') }
        if (Test-Path -LiteralPath $reportPath) { Remove-Item -LiteralPath $reportPath }
    }
}

function Register-Nuke {
    New-Item -ItemType Directory -Path $NukeRoot -Force | Out-Null
    $init = Join-Path $NukeRoot 'init.py'
    $old = ''
    if (Test-Path -LiteralPath $init) { $old = [IO.File]::ReadAllText($init) }
    $new = Remove-ToolRegistration $old
    if ($toolId -eq 'roto') {
        $new = [regex]::Replace($new, '(?m)^# NSVFX[^\r\n]*\r?\n_nsvfx = os\.path\.join\(os\.path\.dirname\(os\.path\.abspath\(__file__\)\), "NSVFX"\)\r?\nif os\.path\.isdir\(_nsvfx\):\r?\n    nuke\.pluginAddPath\(_nsvfx\)\r?\n?', '')
    }
    $literal = ConvertTo-Json ($registrationRoot.Replace('\', '/')) -Compress
    $block = "$beginMarker`r`nimport nuke`r`nnuke.pluginAddPath($literal)`r`n$endMarker`r`n"
    $new = $new.TrimEnd() + "`r`n`r`n" + $block
    if ($old -ne $new) {
        if (Test-Path -LiteralPath $init) { Copy-Item -LiteralPath $init -Destination ($init + '.nsvfx-' + (Get-Date -Format 'yyyyMMdd-HHmmssfff') + '.bak') }
        [IO.File]::WriteAllText($init, $new, (New-Object Text.UTF8Encoding($false)))
    }
}

if ($Uninstall) {
    $init = Join-Path $NukeRoot 'init.py'
    if (Test-Path -LiteralPath $init) {
        $old = [IO.File]::ReadAllText($init)
        $new = Remove-ToolRegistration $old
        if ($old -ne $new) {
            Copy-Item -LiteralPath $init -Destination ($init + '.nsvfx-uninstall-' + (Get-Date -Format 'yyyyMMdd-HHmmssfff') + '.bak')
            [IO.File]::WriteAllText($init, $new, (New-Object Text.UTF8Encoding($false)))
        }
    }
    Write-Output 'NSVFX registration removed. Files, models and cached mattes were kept. Restart Nuke.'
    exit 0
}

if ($CheckOnly -or $Install) {
    if (-not $python) { throw 'AI Python missing. Open SETUP_NSVFX.cmd to select it.' }
    $report = Test-Engine $python
    $report | ConvertTo-Json -Depth 10
    if (-not $report.runtime_ok) { exit 1 }
    if ($Install) { Register-Nuke; Write-Output "NSVFX registered in $NukeRoot. Restart Nuke." }
    if (-not $report.models_ready) { Write-Output 'Add model weights under Nuke\Model before using NSVFX. See MODEL_GUIDE.md.' }
    exit 0
}

$form = New-Object Windows.Forms.Form
$form.Text = 'NSVFX Portable - Advanced Setup'
$form.Size = New-Object Drawing.Size(740, 520)
$form.StartPosition = 'CenterScreen'
$form.FormBorderStyle = 'FixedDialog'
$form.MaximizeBox = $false
function Label([string]$Text, [int]$Y) {
    $control = New-Object Windows.Forms.Label
    $control.Text = $Text; $control.Location = New-Object Drawing.Point(18, $Y); $control.Size = New-Object Drawing.Size(680, 25)
    $form.Controls.Add($control)
}
Label 'NSVFX runs inside Nuke. This registers this folder without copying models.' 18
Label 'AI Python (the portable engine is selected automatically when included):' 55
$pythonBox = New-Object Windows.Forms.TextBox
$pythonBox.Text = $python; $pythonBox.Location = New-Object Drawing.Point(18, 82); $pythonBox.Size = New-Object Drawing.Size(580, 26)
$form.Controls.Add($pythonBox)
$pickPython = New-Object Windows.Forms.Button
$pickPython.Text = 'Browse'; $pickPython.Location = New-Object Drawing.Point(605, 80)
$pickPython.Add_Click({ $dialog = New-Object Windows.Forms.OpenFileDialog; $dialog.Filter = 'Python|python.exe|Executables|*.exe'; if ($dialog.ShowDialog() -eq 'OK') { $pythonBox.Text = $dialog.FileName } })
$form.Controls.Add($pickPython)
Label 'Models folder (existing ComfyUI model paths are also searched):' 123
$modelsBox = New-Object Windows.Forms.TextBox
$modelsBox.Text = $models; $modelsBox.Location = New-Object Drawing.Point(18, 150); $modelsBox.Size = New-Object Drawing.Size(580, 26)
$form.Controls.Add($modelsBox)
$pickModels = New-Object Windows.Forms.Button
$pickModels.Text = 'Browse'; $pickModels.Location = New-Object Drawing.Point(605, 148)
$pickModels.Add_Click({ $dialog = New-Object Windows.Forms.FolderBrowserDialog; if ($dialog.ShowDialog() -eq 'OK') { $modelsBox.Text = $dialog.SelectedPath } })
$form.Controls.Add($pickModels)
$log = New-Object Windows.Forms.TextBox
$log.Multiline = $true; $log.ReadOnly = $true; $log.ScrollBars = 'Vertical'; $log.Location = New-Object Drawing.Point(18, 198); $log.Size = New-Object Drawing.Size(680, 210)
$log.Text = "1. Check installation.`r`n2. Install for Nuke, then restart Nuke.`r`n`r`nNo admin access, internet, ComfyUI server, or manual JSON editing is needed.`r`nMove this folder later? Run setup again to update Nuke's registration."
$form.Controls.Add($log)
$checkButton = New-Object Windows.Forms.Button
$checkButton.Text = 'Check installation'; $checkButton.Location = New-Object Drawing.Point(18, 430); $checkButton.Size = New-Object Drawing.Size(180, 32)
$installButton = New-Object Windows.Forms.Button
$installButton.Text = 'Install for Nuke'; $installButton.Location = New-Object Drawing.Point(218, 430); $installButton.Size = New-Object Drawing.Size(180, 32)
function Run-Setup([bool]$DoInstall) {
    $form.UseWaitCursor = $true; $checkButton.Enabled = $false; $installButton.Enabled = $false
    try {
        Save-Config $pythonBox.Text $modelsBox.Text
        $log.Text = 'Checking AI libraries, GPU and models...'; $form.Refresh()
        $report = Test-Engine $pythonBox.Text
        $log.Text = $report | ConvertTo-Json -Depth 8
        if (-not $report.runtime_ok) { throw 'Check failed. See the report above for missing libraries or NVIDIA CUDA support.' }
        if ($DoInstall) { Register-Nuke; $log.AppendText("`r`n`r`nInstalled. Restart Nuke -> NSVFX -> NSVFX Matte (AI Roto).") }
        else { $log.AppendText("`r`n`r`nReady. Click Install for Nuke.") }
        if (-not $report.models_ready) { $log.AppendText("`r`nAdd model weights under Nuke\Model before using NSVFX. See MODEL_GUIDE.md.") }
    } catch { $log.AppendText("`r`n`r`n" + $_.Exception.Message) }
    finally { $form.UseWaitCursor = $false; $checkButton.Enabled = $true; $installButton.Enabled = $true }
}
$checkButton.Add_Click({ Run-Setup $false })
$installButton.Add_Click({ Run-Setup $true })
$form.Controls.AddRange(@($checkButton, $installButton))
[void]$form.ShowDialog()
