param(
    [switch]$Apply,
    [string]$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
)

$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    $PythonExe = "python"
}

$PollerCmd = "`"$PythonExe`" `"$ProjectRoot\run_poller.py`" --mode yaarwin --type-id 30 --interval 30"
$ApiCmd    = "`"$PythonExe`" -m uvicorn api.server:app --host 127.0.0.1 --port 8000"

Write-Host "WinGo Analytics Scheduled Task Plan (ProjectRoot=$ProjectRoot)"
Write-Host "  1) WinGoAnalytics-Poller -> $PollerCmd"
Write-Host "  2) WinGoAnalytics-API    -> $ApiCmd"

if (-not $Apply) {
    Write-Host "Dry-run mode only. Pass -Apply to register Windows Scheduled Tasks for current user at logon."
    exit 0
}

$Trigger = New-ScheduledTaskTrigger -AtLogOn
$Settings = New-ScheduledTaskSettingsSet -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries

Register-ScheduledTask -TaskName "WinGoAnalytics-Poller" `
    -Action (New-ScheduledTaskAction -Execute $PythonExe -Argument "run_poller.py --mode yaarwin --type-id 30 --interval 30" -WorkingDirectory $ProjectRoot) `
    -Trigger $Trigger -Settings $Settings -Force | Out-Null

Register-ScheduledTask -TaskName "WinGoAnalytics-API" `
    -Action (New-ScheduledTaskAction -Execute $PythonExe -Argument "-m uvicorn api.server:app --host 127.0.0.1 --port 8000" -WorkingDirectory $ProjectRoot) `
    -Trigger $Trigger -Settings $Settings -Force | Out-Null

Write-Host "Registered WinGoAnalytics-Poller and WinGoAnalytics-API tasks successfully."
