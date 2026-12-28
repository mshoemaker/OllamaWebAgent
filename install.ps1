<#
.SYNOPSIS
Install, upgrade or remove Ollama Web Agent (ollama-web, ask-web, ollama-web-remote).

.DESCRIPTION
Installs into its own environment with uv, so no Python, git or admin rights are needed.
Run it again to upgrade. Settings, sessions and memory live in %LOCALAPPDATA%\OllamaWebAgent
and are kept across upgrades and uninstalls.

.EXAMPLE
irm https://raw.githubusercontent.com/mshoemaker/OllamaWebAgent/main/install.ps1 | iex

.EXAMPLE
.\install.ps1 -Model qwen3.5:4b -SearXNG     # also pull a model and start local search (needs Docker)
.\install.ps1 -Uninstall                     # add -Purge to delete settings, sessions and memory too
#>
param(
    [string]$Model = "",      # Ollama model to pull after installing
    [switch]$SearXNG,         # start the local SearXNG container (Docker)
    [string]$Source = "",     # folder, archive URL or git+https URL; default: this folder, else GitHub main
    [switch]$Uninstall,
    [switch]$Purge            # with -Uninstall: also delete the data folder
)

# No "exit" anywhere: under "irm | iex" it would close the user's terminal.
$ErrorActionPreference = "Stop"
$Package = "ollama-web-agent"
$DefaultSource = "https://github.com/mshoemaker/OllamaWebAgent/archive/refs/heads/main.zip"
$DefaultHome = Join-Path $env:LOCALAPPDATA "OllamaWebAgent"
$DataHome = if ($env:OLLAMA_WEB_HOME) { $env:OLLAMA_WEB_HOME } else { $DefaultHome }

function Write-Step([string]$Text) { Write-Host "==> $Text" -ForegroundColor Cyan }

function Invoke-Native([string]$What, [string]$Exe, [string[]]$Arguments) {
    # Windows PowerShell 5.1 can turn a program's stderr into an error, so only trust the exit code.
    $ErrorActionPreference = "Continue"
    & $Exe @Arguments | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "$What failed (exit code $LASTEXITCODE)." }
}

function Find-Uv {
    $cmd = Get-Command uv -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($cmd) { return $cmd.Source }
    $candidate = Join-Path $env:USERPROFILE ".local\bin\uv.exe"
    if (Test-Path $candidate) { return $candidate }
    return $null
}

$uv = Find-Uv

if ($Uninstall) {
    if (-not $uv) { throw "uv was not found, so there is no copy installed by this script." }
    Write-Step "Removing $Package"
    Invoke-Native "Uninstall" $uv @("tool", "uninstall", $Package)
    if ($Purge -and (Test-Path $DefaultHome)) {
        Remove-Item -Recurse -Force $DefaultHome
        Write-Host "Deleted $DefaultHome"
    }
    if (Test-Path $DataHome) { Write-Host "Kept your settings, sessions and memory in $DataHome" }
    return
}

if (-not $uv) {
    Write-Step "Installing uv (Python tool manager, from astral.sh)"
    # A child process, because the uv installer may call exit.
    Invoke-Native "uv install" "powershell.exe" @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", "irm https://astral.sh/uv/install.ps1 | iex")
    $uv = Find-Uv
    if (-not $uv) { throw "uv was installed but not found. Open a new terminal and run this again." }
}

if (-not $Source) {
    $isCheckout = $PSScriptRoot -and (Test-Path (Join-Path $PSScriptRoot "ollama_web\paths.py"))
    $Source = if ($isCheckout) { $PSScriptRoot } else { $DefaultSource }
}
Write-Step "Installing $Package from $Source"
Invoke-Native "Install" $uv @(
    "tool", "install", "--force", "--python", "3.12",
    "--reinstall-package", $Package, "--refresh-package", $Package, $Source)

$binDir = (& $uv tool dir --bin | Select-Object -First 1).Trim()
$exe = Join-Path $binDir "ollama-web.exe"
Write-Step "Checking the installed command"
Invoke-Native "ollama-web" $exe @("--sessions")   # also creates the data folder and starter files

$needNewTerminal = ($env:PATH -split ";" | ForEach-Object { $_.TrimEnd("\") }) -notcontains $binDir.TrimEnd("\")
if ($needNewTerminal) {
    Invoke-Native "PATH update" $uv @("tool", "update-shell")
    $env:PATH = "$binDir;$env:PATH"
}

$ollama = Get-Command ollama -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $ollama) {
    Write-Warning "Ollama is not installed. Get it with: winget install Ollama.Ollama"
    if ($Model) { Write-Warning "Then run: ollama pull $Model" }
} elseif ($Model) {
    Write-Step "Pulling $Model"
    Invoke-Native "Model pull" $ollama.Source @("pull", $Model)
}

if ($SearXNG) {
    if (Get-Command docker -ErrorAction SilentlyContinue) {
        Write-Step "Starting SearXNG"
        Invoke-Native "SearXNG start" "powershell.exe" @(
            "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", (Join-Path $DataHome "start-searxng.ps1"))
    } else {
        Write-Warning "Docker was not found, so SearXNG was not started. Web search will use DuckDuckGo."
    }
}

Write-Host ""
Write-Host "Installed. Start it with: ollama-web" -ForegroundColor Green
Write-Host "Settings, sessions and memory: $DataHome"
if ($needNewTerminal) { Write-Host "Other terminals that are already open need a restart to find the command." }
if ($ollama -and -not $Model) { Write-Host "No model yet? Run: ollama pull qwen3.5:4b" }
