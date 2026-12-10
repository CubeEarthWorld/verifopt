#Requires -Version 5.1
<#
.SYNOPSIS
  Launch the VerifOpt WebUI on Windows (PowerShell 5.1+).
.EXAMPLE
  .\webui\start_webui.ps1
  .\webui\start_webui.ps1 -Host 127.0.0.1 -Port 8765 -NoBrowser
#>
[CmdletBinding()]
param(
    [Alias("Host")]
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8765,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"

$WebuiDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent $WebuiDir

# Locate Python interpreter (.venv first, then PATH)
$PythonExe = $null
$PythonPrefixArgs = @()
$VenvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (Test-Path $VenvPy) {
    $PythonExe = $VenvPy
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    $PythonExe = (Get-Command python).Source
} elseif (Get-Command py -ErrorAction SilentlyContinue) {
    $PythonExe = (Get-Command py).Source
    $PythonPrefixArgs = @("-3")
} else {
    Write-Error "Python 3.10+ not found. Create .venv or install Python 3 first."
    exit 1
}

# Verify fastapi & uvicorn are available
& $PythonExe @PythonPrefixArgs -c "import fastapi, uvicorn" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "[VerifOpt WebUI] Missing web dependencies (fastapi, uvicorn)." -ForegroundColor Yellow
    Write-Host "Install with:"
    Write-Host "  uv pip install --python `"$PythonExe`" -r `"$WebuiDir\requirements.txt`""
    Write-Host "  # or: `"$PythonExe`" -m pip install -r `"$WebuiDir\requirements.txt`""
    exit 1
}

$BrowserHost = if ($BindHost -eq "0.0.0.0" -or $BindHost -eq "::") { "127.0.0.1" } else { $BindHost }
$Url = "http://${BrowserHost}:${Port}"
Write-Host "[VerifOpt WebUI] Python: $PythonExe"
Write-Host "[VerifOpt WebUI] Serving at $Url"

if (-not $NoBrowser) {
    # Open default browser briefly after server starts listening
    Start-Job -ScriptBlock {
        param($TargetUrl)
        Start-Sleep -Milliseconds 1200
        Start-Process $TargetUrl
    } -ArgumentList $Url | Out-Null
}

$ServerScript = Join-Path $WebuiDir "server.py"
& $PythonExe @PythonPrefixArgs $ServerScript --host $BindHost --port $Port
exit $LASTEXITCODE
