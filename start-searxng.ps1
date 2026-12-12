# Start the local SearXNG Docker container on http://127.0.0.1:8888
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# Auto-create searxng/settings.yml with a fresh random secret_key on first run
$settingsPath = Join-Path $PSScriptRoot "searxng\settings.yml"
$examplePath  = Join-Path $PSScriptRoot "searxng\settings.example.yml"
if (-not (Test-Path $settingsPath) -and (Test-Path $examplePath)) {
    $key = -join ((1..32) | ForEach-Object { '{0:x2}' -f (Get-Random -Maximum 256) })
    $cfg = (Get-Content $examplePath -Raw) -replace 'REPLACE_WITH_RANDOM_KEY', $key
    Set-Content -Path $settingsPath -Value $cfg -NoNewline
    Write-Host "Generated searxng/settings.yml with a fresh secret_key." -ForegroundColor Cyan
}

cmd /c "docker info >nul 2>&1"   # via cmd: Windows PowerShell 5.1 + Stop turns Docker stderr warnings into errors
if ($LASTEXITCODE -ne 0) {
    Write-Host "Starting Docker Desktop..." -ForegroundColor Cyan
    Start-Process explorer.exe -ArgumentList '"C:\Program Files\Docker\Docker\Docker Desktop.exe"'
    for ($i = 0; $i -lt 30; $i++) {
        Start-Sleep -Seconds 2
        cmd /c "docker info >nul 2>&1"
        if ($LASTEXITCODE -eq 0) { break }
    }
}

docker compose up -d
Write-Host "SearXNG is running at http://127.0.0.1:8888" -ForegroundColor Green
