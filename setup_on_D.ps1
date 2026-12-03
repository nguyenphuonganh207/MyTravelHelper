# Installs everything on the same drive as this folder (e.g. D:) instead of C:.
# Run from this folder:
#   powershell -ExecutionPolicy Bypass -File .\setup_on_D.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$drive = Split-Path $PSScriptRoot -Qualifier          # e.g. "D:"
$base  = Join-Path $drive "MyTravelHelper_cache"
$tmp   = Join-Path $base "tmp"
$pip   = Join-Path $base "pip"
$hf    = Join-Path $base "hf"
New-Item -ItemType Directory -Force $tmp, $pip, $hf | Out-Null

# This window: temp files, pip cache and model cache all go to the D: drive.
$env:TEMP = $tmp; $env:TMP = $tmp
$env:PIP_CACHE_DIR = $pip
$env:HF_HOME = $hf
# Later terminals: keep pip cache and model cache on D: too.
setx PIP_CACHE_DIR $pip | Out-Null
setx HF_HOME $hf | Out-Null

if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
    python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "Could not create .venv" }
}
$py = (Resolve-Path ".\.venv\Scripts\python.exe").Path   # no activation needed
$prefix = & $py -c "import sys; print(sys.prefix)"
Write-Host "Installing into: $prefix"
if (-not $prefix.StartsWith($drive, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "The virtual environment is not on $drive. Stop."
}

& $py -m pip install -r requirements-dev.txt --default-timeout=120 --retries 10
if ($LASTEXITCODE -ne 0) { throw "pip install failed (run this script again to resume)" }

& $py download_models.py
if ($LASTEXITCODE -ne 0) { throw "Model download failed (run this script again to resume)" }

Write-Host ""
Write-Host "Done. Models are in $(Join-Path $PSScriptRoot "models")"
Write-Host "Start the notebook from THIS window with:  .\.venv\Scripts\python.exe -m notebook MyTravelHelper.ipynb"
Write-Host "Start the app with:                       .\.venv\Scripts\python.exe -m streamlit run app.py"