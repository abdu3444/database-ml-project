# Starts the local PostgreSQL 16 server if it is not already running.
# Used by the VS Code task "Start PostgreSQL" (F5 runs it before the API).
# Data folder and log file follow the README (Option B: local installation).

$pgCtl   = "C:\Program Files\PostgreSQL\16\bin\pg_ctl.exe"
$dataDir = Join-Path $HOME "pgdata16"
$logFile = Join-Path $HOME "pgdata16.log"   # kept OUTSIDE the data folder

if (-not (Test-Path $pgCtl)) {
    Write-Host "pg_ctl not found at $pgCtl - is PostgreSQL 16 installed?"
    exit 1
}

& $pgCtl -D $dataDir status *> $null
if ($LASTEXITCODE -eq 0) {
    Write-Host "PostgreSQL is already running."
    exit 0
}

Write-Host "Starting PostgreSQL ..."
& $pgCtl -D $dataDir -l $logFile -w start
if ($LASTEXITCODE -ne 0) {
    Write-Host "PostgreSQL could not be started. See $logFile"
    exit 1
}
Write-Host "PostgreSQL is running."
