# Sets up Denoise Trainer in this folder and puts a shortcut on the desktop. "Open Denoise Trainer.cmd" runs it when needed.
# Safe to run again. -Yes answers every question with yes, -NoShortcut leaves the desktop alone.
param([switch]$Yes, [switch]$NoShortcut)
$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
$venv = Join-Path $here '.venv'
$python = Join-Path $venv 'Scripts\python.exe'
$needs = Join-Path $here 'requirements.txt'

function Stop-Setup([string]$text) { Write-Host ''; Write-Host $text -ForegroundColor Yellow; exit 1 }
function Confirm-Step([string]$question) { $Yes -or (Read-Host "$question (y/n)") -match '^\s*y' }
function Test-Python([string]$exe) {  # does this one run, and is it a 64-bit 3.12?
    if (-not $exe -or -not (Test-Path $exe)) { return $false }
    try { $v = & $exe -c "import sys; print(*sys.version_info[:2], sys.maxsize > 2**32)" } catch { return $false }
    "$v" -eq '3 12 True'
}
function Find-Python {
    $places = @("$env:LOCALAPPDATA\Programs\Python\Python312\python.exe", "$env:ProgramFiles\Python312\python.exe", 'C:\Python312\python.exe')
    if (Get-Command py -ErrorAction SilentlyContinue) { try { $places += & py -3.12 -c "import sys; print(sys.executable)" 2>$null } catch { } }
    $places | Where-Object { Test-Python $_ } | Select-Object -First 1
}

Write-Host 'Denoise Trainer: checking this PC...'
if ($env:PROCESSOR_ARCHITECTURE -ne 'AMD64') { Stop-Setup 'This needs 64-bit Windows on an Intel or AMD processor.' }
if (-not (Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match 'NVIDIA' })) {
    Stop-Setup 'No NVIDIA graphics card was found. Training needs one (GeForce RTX 20 series or newer). Nothing was downloaded.'
}
if ($here -match 'OneDrive') { Write-Host 'This folder is in OneDrive, which would upload many GB. Better: move it, for example to C:\DenoiseTrainer.' -ForegroundColor Yellow }

if (-not (Test-Python $python)) {
    $base = Find-Python
    if (-not $base) {
        Write-Host ''
        Write-Host 'Python 3.12 is needed (free, about 26 MB, from python.org).'
        if (-not (Get-Command winget -ErrorAction SilentlyContinue)) { Stop-Setup 'Install Python 3.12 (64-bit) from https://www.python.org/downloads/release/python-31210/ and start this again.' }
        if (-not (Confirm-Step 'Install it now with winget, only for your Windows account?')) { Stop-Setup 'Nothing was installed.' }
        & winget install --id Python.Python.3.12 --exact --source winget --scope user --accept-package-agreements --accept-source-agreements
        $base = Find-Python
        if (-not $base) { Stop-Setup 'Python could not be installed. Get version 3.12 (64-bit) from https://www.python.org/downloads/release/python-31210/ and start this again.' }
    }
    Write-Host 'Making a private Python environment in this folder...'
    & $base -m venv --clear $venv
    if ($LASTEXITCODE) { Stop-Setup 'The Python environment could not be made. Is this folder write-protected?' }
}

# asked this way because Windows PowerShell treats any error text from a program as a reason to stop
$missing = & $python -c "import importlib.util as u; print(' '.join(n for n in ('torch', 'PySide6', 'rawpy', 'onnx', 'PIL', 'numpy') if u.find_spec(n) is None))"
if ($missing) {
    $free = (Get-PSDrive (Split-Path $here -Qualifier).TrimEnd(':')).Free / 1GB
    if ($free -lt 8) { Stop-Setup ('Only {0:N1} GB is free on this disk. The setup needs about 8 GB for a moment and keeps 4 GB.' -f $free) }
    Write-Host ''
    Write-Host 'This downloads about 2.4 GB, once, into this folder (4 GB on disk):'
    Write-Host '  PyTorch, about 570 MB, from download.pytorch.org'
    Write-Host '  NVIDIA files that PyTorch needs, about 1.7 GB, from pypi.nvidia.com and pypi.org'
    Write-Host '  PySide6 (the window), about 85 MB, from pypi.org'
    Write-Host '  Small helper packages, about 35 MB, from pypi.org'
    if (-not (Confirm-Step 'Go ahead?')) { Stop-Setup 'Nothing was downloaded.' }
}
& $python -m pip install --disable-pip-version-check --quiet --progress-bar on -r $needs
if ($LASTEXITCODE) { Stop-Setup 'The download did not finish. Start this again to carry on.' }

& $python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"
if ($LASTEXITCODE) {
    Write-Host 'PyTorch cannot use the graphics card yet. Update the NVIDIA driver from nvidia.com/drivers, then open the app again.' -ForegroundColor Yellow
    if (-not $Yes) { Read-Host 'Press Enter to open the app anyway' | Out-Null }
}

if (-not $NoShortcut) {
    $link = Join-Path ([Environment]::GetFolderPath('Desktop')) 'Denoise Trainer.lnk'
    $s = (New-Object -ComObject WScript.Shell).CreateShortcut($link)
    $s.TargetPath = Join-Path $venv 'Scripts\pythonw.exe'
    $s.Arguments = '-m denoise_trainer'
    $s.WorkingDirectory = $here
    $s.IconLocation = Join-Path $here 'denoise_trainer\ui\icon.ico'
    $s.Description = 'Train your own denoise model for LightCraft'
    $s.Save()
    Write-Host "Ready. From now on, open it with the shortcut on your desktop: Denoise Trainer" -ForegroundColor Green
}
Copy-Item $needs (Join-Path $venv 'ready.txt') -Force  # tells the start file that this version is set up
