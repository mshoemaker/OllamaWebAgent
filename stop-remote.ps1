$ErrorActionPreference = "SilentlyContinue"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$LogDir = Join-Path $RepoRoot "logs"

foreach ($name in @("remote_server.pid", "remote_tunnel.pid")) {
    $f = Join-Path $LogDir $name
    if (Test-Path $f) {
        $pidVal = (Get-Content $f | Select-Object -First 1)
        if ($pidVal -match '^\d+$') {
            & taskkill.exe /PID ([int]$pidVal) /T /F 2>$null | Out-Null
            Write-Host "Stopped $name (PID $pidVal)"
        }
        Remove-Item $f -Force
    }
}

$tsFlag = Join-Path $LogDir "remote_tailscale.flag"
if (Test-Path $tsFlag) {
    $tsBin = (Get-Command tailscale -ErrorAction SilentlyContinue).Source
    if (-not $tsBin) {
        foreach ($cand in @("C:\Program Files\Tailscale\tailscale.exe", "C:\Program Files (x86)\Tailscale\tailscale.exe")) {
            if (Test-Path $cand) { $tsBin = $cand; break }
        }
    }
    if ($tsBin) {
        & $tsBin serve --https=443 off 2>$null
    }
    Remove-Item $tsFlag -Force
}
Write-Host "OllamaWebAgent Remote stopped."
