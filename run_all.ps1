Set-Location $PSScriptRoot
if (-not (Test-Path ".venv")) { python -m venv .venv }
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip
& $py -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "pip install failed" }
if (-not (Test-Path "data\raw\roads.json")) { & .\run_overpass.ps1 }
foreach ($s in "01_download_dem_rain.py","02_prepare_layers.py","03_terrain.py",
               "07_rainfall_trigger.py","04_dataset.py","05_train.py","06_map.py","08_figures.py") {
    Write-Host "`n=== $s ===" -ForegroundColor Cyan
    & $py $s
    if ($LASTEXITCODE -ne 0) { throw "$s failed - read the message above" }
}
