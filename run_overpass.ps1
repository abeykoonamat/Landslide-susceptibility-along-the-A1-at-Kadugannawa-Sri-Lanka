Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force "data\raw" | Out-Null
$url = "https://overpass-api.de/api/interpreter"
foreach ($q in Get-ChildItem "queries\*.overpassql") {
    $out = "data\raw\$($q.BaseName).json"
    Write-Host "Downloading $($q.BaseName) ..."
    try {
        Invoke-WebRequest -Uri $url -Method Post -Body @{ data = (Get-Content -Raw $q.FullName) } `
            -UserAgent "A1-landslide-study/1.0" -OutFile $out -TimeoutSec 900 -UseBasicParsing
        "{0}: {1:N1} MB, extracted {2}" -f $q.BaseName, ((Get-Item $out).Length/1MB), (Get-Date -Format "yyyy-MM-dd") |
            Tee-Object -FilePath "data\raw\extract_log.txt" -Append
    } catch {
        Write-Warning "$($q.BaseName) failed: $($_.Exception.Message). Wait a minute and re-run, or use overpass-turbo.eu."
    }
    Start-Sleep -Seconds 20
}
