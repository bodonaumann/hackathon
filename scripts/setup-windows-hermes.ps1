<#
.SYNOPSIS
Configure a Windows team laptop with Hermes Agent (App + CLI) connected to the Azure H100 vLLM pool.

.DESCRIPTION
Installs uv + hermes-agent if missing, writes %USERPROFILE%\.hermes\config.yaml and .env
pointing at the Hackathon H100 cluster, creates a helper to start the SSH tunnel to the
Central Workspace VM (default, keeping H100 port 8000 off the public internet), and verifies
the OpenAI-compatible /v1/models endpoint.

.EXAMPLE
# SSH tunnel mode (recommended; Workspace VM load-balances to all H100 VMs over private VNet)
.\scripts\setup-windows-hermes.ps1 `
  -WorkspaceHost 20.1.2.3 `
  -SshKeyPath "$env:USERPROFILE\.ssh\hackathon_ed25519" `
  -ModelId "Qwen/Qwen3-32B-FP8" `
  -ApiKey "<HACKATHON_LLM_API_KEY>"

.EXAMPLE
# Direct HTTPS gateway mode (when Workspace VM has --model-domain TLS enabled)
.\scripts\setup-windows-hermes.ps1 `
  -ApiBase "https://llm.hackathon.example.com/v1" `
  -ModelId "Qwen/Qwen3-32B-FP8" `
  -ApiKey "<HACKATHON_LLM_API_KEY>"
#>

[CmdletBinding()]
param(
    [string]$WorkspaceHost = "",
    [string]$WorkspaceUser = "hackathon",
    [string]$SshKeyPath = "$env:USERPROFILE\.ssh\hackathon_ed25519",
    [int]$LocalPort = 8787,
    [string]$ApiBase = "",
    [Parameter(Mandatory = $true)]
    [string]$ModelId,
    [Parameter(Mandatory = $true)]
    [string]$ApiKey,
    [switch]$SkipInstall,
    [switch]$StartTunnel,
    [switch]$LaunchApp
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($ApiBase)) {
    if ([string]::IsNullOrWhiteSpace($WorkspaceHost)) {
        throw "Provide either -WorkspaceHost (SSH tunnel mode) or -ApiBase (direct HTTPS endpoint)."
    }
    $ApiBase = "http://127.0.0.1:$LocalPort/api/vlm/v1"
}
$ApiBase = $ApiBase.TrimEnd("/")

if (-not $SkipInstall) {
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        Write-Host "[1/4] Installing uv..." -ForegroundColor Cyan
        irm https://astral.sh/uv/install.ps1 | iex
        $uvBin = Join-Path $env:USERPROFILE ".local\bin"
        if (Test-Path $uvBin) { $env:Path = "$uvBin;$env:Path" }
    } else {
        Write-Host "[1/4] uv already installed." -ForegroundColor Green
    }

    if (-not (Get-Command hermes -ErrorAction SilentlyContinue)) {
        Write-Host "[2/4] Installing hermes-agent via uv tool..." -ForegroundColor Cyan
        uv tool install --python 3.12 hermes-agent
        $uvBin = Join-Path $env:USERPROFILE ".local\bin"
        if (Test-Path $uvBin) { $env:Path = "$uvBin;$env:Path" }
    } else {
        Write-Host "[2/4] hermes already installed." -ForegroundColor Green
    }
}

$hermesDir = Join-Path $env:USERPROFILE ".hermes"
New-Item -ItemType Directory -Force -Path $hermesDir | Out-Null

$configPath = Join-Path $hermesDir "config.yaml"
$envPath = Join-Path $hermesDir ".env"

$configYaml = @"
model:
  default: $ModelId
  provider: vlm-gate
providers:
  vlm-gate:
    name: Hackathon VLM Gate Cluster
    api: $ApiBase
    key_env: HACKATHON_LLM_API_KEY
    default_model: $ModelId
    transport: chat_completions
    discover_models: false
toolsets:
- file
- terminal
compression:
  enabled: true
  threshold: 0.7
"@

Write-Host "[3/4] Writing $configPath and $envPath..." -ForegroundColor Cyan
Set-Content -Path $configPath -Value $configYaml -Encoding UTF8

$envLines = @()
if (Test-Path $envPath) {
    $envLines = Get-Content -Path $envPath | Where-Object { $_ -notmatch "^HACKATHON_LLM_API_KEY=" }
}
$envLines += "HACKATHON_LLM_API_KEY=$ApiKey"
Set-Content -Path $envPath -Value ($envLines -join "`n") -Encoding UTF8

# Restrict .env ACL to current user only
try {
    icacls $envPath /inheritance:r /grant:r "$($env:USERNAME):(R,W)" | Out-Null
} catch {
    Write-Warning "Could not tighten ACL on $envPath: $_"
}

$tunnelScript = Join-Path $hermesDir "start-hackathon-tunnel.ps1"
if (-not [string]::IsNullOrWhiteSpace($WorkspaceHost)) {
    $tunnelBody = @"
# Forward local 127.0.0.1:$LocalPort -> Workspace-1 VM 127.0.0.1:8787 (nginx -> VLM Gate pool)
param([switch]`$Background)
`$sshArgs = @(
    "-N",
    "-o", "ExitOnForwardFailure=yes",
    "-o", "ServerAliveInterval=30",
    "-o", "ServerAliveCountMax=3",
    "-i", "$SshKeyPath",
    "-L", "127.0.0.1:$LocalPort:127.0.0.1:8787",
    "$WorkspaceUser@$WorkspaceHost"
)
if (`$Background) {
    Start-Process -FilePath "ssh" -ArgumentList `$sshArgs -WindowStyle Minimized
    Write-Host "Started SSH tunnel in background -> http://127.0.0.1:$LocalPort/api/vlm/v1"
} else {
    Write-Host "Starting SSH tunnel (Ctrl+C to stop) -> http://127.0.0.1:$LocalPort/api/vlm/v1"
    & ssh @sshArgs
}
"@
    Set-Content -Path $tunnelScript -Value $tunnelBody -Encoding UTF8
    if ($StartTunnel) {
        & $tunnelScript -Background
        Start-Sleep -Seconds 2
    }
}

Write-Host "[4/4] Probing $ApiBase/models..." -ForegroundColor Cyan
try {
    $headers = @{ Authorization = "Bearer $ApiKey" }
    $resp = Invoke-RestMethod -Uri "$ApiBase/models" -Headers $headers -TimeoutSec 5
    $ids = ($resp.data | ForEach-Object { $_.id }) -join ", "
    Write-Host "Connected! Available models: $ids" -ForegroundColor Green
} catch {
    Write-Warning "Model endpoint not reachable yet ($ApiBase/models)."
    if (-not [string]::IsNullOrWhiteSpace($WorkspaceHost)) {
        Write-Host "Start the SSH tunnel first: powershell -ExecutionPolicy Bypass -File `"$tunnelScript`"" -ForegroundColor Yellow
    }
}

Write-Host ""
Write-Host "Hermes is configured for $ModelId ($ApiBase)." -ForegroundColor Green
Write-Host "Launch options on Windows:"
Write-Host "  1. Hermes Web App (fastest):  hermes dashboard   (opens http://127.0.0.1:9119)"
Write-Host "  2. Hermes Desktop App:        hermes desktop     (Electron GUI; requires Node.js)"
Write-Host "  3. Hermes CLI:                hermes chat"

if ($LaunchApp) {
    hermes dashboard
}
