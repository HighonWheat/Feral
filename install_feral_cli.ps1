# Installs the global `feral` terminal command into ~/.local/bin (already on Windows User PATH)
# and registers the editable Python entry point in the active Python environment.

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$PythonExe = (Get-Command python).Source

$LocalBin = Join-Path $env:USERPROFILE ".local\bin"
if (-not (Test-Path $LocalBin)) {
    New-Item -ItemType Directory -Path $LocalBin -Force | Out-Null
}

$ShimCmd = Join-Path $LocalBin "feral.cmd"
$CmdContent = "@echo off`r`n`"$PythonExe`" `"$RepoRoot\feral_cli.py`" %*`r`n"
Set-Content -Path $ShimCmd -Value $CmdContent -Encoding ASCII

# Also create a bash/POSIX wrapper in ~/.local/bin/feral for Git Bash / WSL interop
$ShimSh = Join-Path $LocalBin "feral"
$PyPosix = $PythonExe -replace '\\', '/'
$RepoPosix = $RepoRoot -replace '\\', '/'
$ShContent = "#!/usr/bin/env sh`nexec `"$PyPosix`" `"$RepoPosix/feral_cli.py`" `"`$@`"`n"
[System.IO.File]::WriteAllText($ShimSh, $ShContent, (New-Object System.Text.UTF8Encoding($false)))

Write-Host "Installed global CLI shim -> $ShimCmd"
Write-Host "Target Python             -> $PythonExe"
