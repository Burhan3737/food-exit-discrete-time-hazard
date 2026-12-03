# Windows setup: creates .venv with Python 3.12 and installs the pinned packages.
# Run from the repo root:   powershell -ExecutionPolicy Bypass -File setup.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path ".venv")) {
    Write-Host "Creating .venv (Python 3.12)..."
    py -3.12 -m venv .venv
    if ($LASTEXITCODE -ne 0) { python -m venv .venv }
}
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "pip install failed (see the long-path note in README.md)" }

& .\.venv\Scripts\python.exe -c "import pandas, geopandas, scipy, statsmodels; print('OK  pandas', pandas.__version__, '| geopandas', geopandas.__version__)"
Write-Host ""
Write-Host "Next:  .\.venv\Scripts\python.exe run_pipeline.py"
