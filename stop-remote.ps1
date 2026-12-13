$ErrorActionPreference = "SilentlyContinue"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$LogDir = Join-Path $RepoRoot "logs"

foreach ($name in @("remote_server.pid", "remote_tunnel.pid")) {
    $f = Join-Path $LogDir $name
    if (Test-Path $f) {
        $pidVal = (Get-Content $f | Select-Object -First 1)
        if ($pidVal -match '^\d+$') {
            Stop-Process -Id ([int]$pidVal) -Force
            Write-Host "Stopped $name (PID $pidVal)"
        }
        Remove-Item $f -Force
    }
}

$tsFlag = Join-Path $LogDir "remote_tailscale.flag"
if (Test-Path $tsFlag) {
    if (Get-Command tailscale -ErrorAction SilentlyContinue) {
        & tailscale serve --https=443 off 2>$null
    }
    Remove-Item $tsFlag -Force
}
Write-Host "OllamaWebAgent Remote stopped."
