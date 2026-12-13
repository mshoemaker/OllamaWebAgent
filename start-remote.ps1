<#
.SYNOPSIS
Start OllamaWebAgent Remote Control (127.0.0.1) and optionally attach a Tailscale or Cloudflare tunnel.

.EXAMPLE
.\start-remote.ps1                           # Local only (http://127.0.0.1:8765)
.\start-remote.ps1 -Tunnel tailscale         # Private HTTPS via Tailscale Serve (*.ts.net)
.\start-remote.ps1 -Tunnel cloudflare        # Temporary quick tunnel (locked to plan mode + auth token)
#>
param(
    [ValidateSet("none", "tailscale", "cloudflare")]
    [string]$Tunnel = "none",
    [int]$Port = 8765,
    [ValidateSet("plan", "ask", "accept-edits")]
    [string]$Mode = "plan",
    [string]$Model = "",
    [string[]]$AllowedHost = @(),
    [switch]$RotateToken
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Py = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$LogDir = Join-Path $RepoRoot "logs"
New-Item -ItemType Directory -Force $LogDir | Out-Null

$PidFile = Join-Path $LogDir "remote_server.pid"
$TunnelPidFile = Join-Path $LogDir "remote_tunnel.pid"
$OutLog = Join-Path $LogDir "remote_server.log"
$ErrLog = Join-Path $LogDir "remote_server.err.log"

if (Test-Path $PidFile) {
    $oldPid = (Get-Content $PidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
    if ($oldPid -and (Get-Process -Id $oldPid -ErrorAction SilentlyContinue)) {
        Write-Host "OllamaWebAgent Remote is already running (PID $oldPid). Run .\stop-remote.ps1 first to restart."
        exit 0
    }
}

$argsList = @("-m", "ollama_web.remote", "--host", "127.0.0.1", "--port", "$Port", "--mode", $Mode)
if ($Model) { $argsList += @("--model", $Model) }
if ($RotateToken) { $argsList += "--rotate-token" }

$hosts = New-Object System.Collections.Generic.List[string]
foreach ($h in $AllowedHost) { if ($h) { $hosts.Add($h) } }

if ($Tunnel -eq "tailscale") {
    $hosts.Add("*.ts.net")
    $argsList += "--secure-cookies"
} elseif ($Tunnel -eq "cloudflare") {
    if ($Mode -ne "plan") {
        Write-Warning "Cloudflare quick tunnels have no external login gate; forcing -Mode plan for safety. Use Cloudflare Access with a named tunnel for write/shell access."
        $argsList[$argsList.IndexOf("--mode") + 1] = "plan"
    }
    $hosts.Add("*.trycloudflare.com")
    $argsList += "--secure-cookies"
}

foreach ($h in ($hosts | Select-Object -Unique)) {
    $argsList += @("--allowed-host", $h)
}

$quotedArgs = ($argsList | ForEach-Object {
    if ($_ -match '\s') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ }
}) -join ' '
$cmdLine = "cmd.exe /c `"`"$Py`" $quotedArgs > `"$OutLog`" 2> `"$ErrLog`"`""

# Launch via Win32_Process.Create so the server is detached from SSH / terminal Job Objects.
$created = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine      = $cmdLine
    CurrentDirectory = $RepoRoot
}
if ($created.ReturnValue -ne 0) {
    Write-Error "Failed to launch remote server (Win32_Process.Create returned $($created.ReturnValue))."
    exit 1
}

# Wait for local health check
$ready = $false
for ($i = 0; $i -lt 30; $i++) {
    Start-Sleep -Milliseconds 300
    try {
        $resp = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/api/health" -TimeoutSec 2
        if ($resp.ok) { $ready = $true; break }
    } catch {}
}

if (-not $ready) {
    Write-Error "Remote server failed to start. Check $ErrLog"
    exit 1
}

$listenPid = (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty OwningProcess)
if (-not $listenPid) { $listenPid = $created.ProcessId }
$listenPid | Set-Content -Path $PidFile -Encoding ascii

Write-Host "OllamaWebAgent Remote started (PID $listenPid) on http://127.0.0.1:$Port"
$tokenPath = Join-Path $env:USERPROFILE ".ollama-web-remote-token"
if (Test-Path $tokenPath) {
    Write-Host "Auth token file: $tokenPath"
}

if ($Tunnel -eq "tailscale") {
    $tsBin = (Get-Command tailscale -ErrorAction SilentlyContinue).Source
    if (-not $tsBin) {
        foreach ($cand in @("C:\Program Files\Tailscale\tailscale.exe", "C:\Program Files (x86)\Tailscale\tailscale.exe")) {
            if (Test-Path $cand) { $tsBin = $cand; break }
        }
    }
    if (-not $tsBin) {
        Write-Warning "tailscale CLI not found. Install with: winget install Tailscale.Tailscale"
        exit 0
    }
    & $tsBin serve --bg "http://127.0.0.1:$Port"
    if ($LASTEXITCODE -eq 0) {
        "443" | Set-Content -Path (Join-Path $LogDir "remote_tailscale.flag") -Encoding ascii
    }
    & $tsBin serve status
} elseif ($Tunnel -eq "cloudflare") {
    $cf = Get-Command cloudflared -ErrorAction SilentlyContinue
    if (-not $cf) {
        Write-Warning "cloudflared CLI not found. Install with: winget install Cloudflare.cloudflared"
        exit 0
    }
    $cfLog = Join-Path $LogDir "remote_cloudflared.log"
    $cfErr = Join-Path $LogDir "remote_cloudflared.err.log"
    $cfProc = Start-Process -FilePath $cf.Source -ArgumentList @("tunnel", "--url", "http://127.0.0.1:$Port") `
        -WindowStyle Hidden -PassThru -RedirectStandardOutput $cfLog -RedirectStandardError $cfErr
    $cfProc.Id | Set-Content -Path $TunnelPidFile -Encoding ascii

    $url = ""
    for ($i = 0; $i -lt 30; $i++) {
        Start-Sleep -Milliseconds 500
        $txt = (Get-Content $cfErr -Raw -ErrorAction SilentlyContinue) + (Get-Content $cfLog -Raw -ErrorAction SilentlyContinue)
        if ($txt -match 'https://[a-z0-9-]+\.trycloudflare\.com') {
            $url = $Matches[0]
            break
        }
    }
    if ($url) {
        Write-Host "Cloudflare quick tunnel (PID $($cfProc.Id)): $url"
    } else {
        Write-Warning "cloudflared started (PID $($cfProc.Id)) but URL not yet visible. Check $cfErr"
    }
}
