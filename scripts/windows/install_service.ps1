<#
.SYNOPSIS
Enterprise Windows Scheduled Task / Service Provisioner for WinGo Analytics.

.DESCRIPTION
Registers WinGo Production Supervisor as a persistent, self-healing Windows Scheduled Task
that automatically launches on system boot or user logon with highest privileges,
exponential failure recovery, and zero manual intervention.

.PARAMETER Apply
When specified, applies the task registration to the Windows Task Scheduler.
#>

param(
    [switch]$Apply,
    [string]$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
)

$TaskName = "WinGoProductionSupervisor"
$BatchLauncher = Join-Path $ProjectRoot "start_production.bat"

if (-not (Test-Path $BatchLauncher)) {
    Write-Error "Launcher script missing at $BatchLauncher"
    exit 1
}

Write-Host "========================================================================" -ForegroundColor Cyan
Write-Host "  WinGo Enterprise Service Provisioner (Windows Task Scheduler)         " -ForegroundColor Cyan
Write-Host "========================================================================" -ForegroundColor Cyan
Write-Host " Target Task Name: $TaskName"
Write-Host " Execution Target: $BatchLauncher --background"
Write-Host " Working Directory: $ProjectRoot"
Write-Host " Restart Policy: 5 restarts with 1-minute retry interval on fault"
Write-Host "------------------------------------------------------------------------"

if (-not $Apply) {
    Write-Host "[INFO] Dry-run complete. Run with -Apply to register into Windows Task Scheduler:" -ForegroundColor Yellow
    Write-Host "       powershell -ExecutionPolicy Bypass -File .\scripts\windows\install_service.ps1 -Apply" -ForegroundColor White
    exit 0
}

# 1. Triggers: At Startup and At Logon
$TriggerBoot = New-ScheduledTaskTrigger -AtStartup
$TriggerLogon = New-ScheduledTaskTrigger -AtLogOn

# 2. Resilient Settings: restart up to 5 times on unexpected termination
$Settings = New-ScheduledTaskSettingsSet `
    -RestartCount 5 `
    -RestartInterval (New-TimeSpan -Minutes 1) `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -ExecutionTimeLimit (New-TimeSpan -Days 365) `
    -Priority 4

# 3. Action: Launch batch launcher in background mode
$Action = New-ScheduledTaskAction `
    -Execute "cmd.exe" `
    -Argument "/c `"$BatchLauncher`" --background" `
    -WorkingDirectory $ProjectRoot

# 4. Register with Highest Available RunLevel
try {
    Register-ScheduledTask `
        -TaskName $TaskName `
        -Trigger $TriggerBoot, $TriggerLogon `
        -Action $Action `
        -Settings $Settings `
        -RunLevel Highest `
        -Force | Out-Null

    Write-Host "[SUCCESS] Task '$TaskName' registered successfully!" -ForegroundColor Green
    Write-Host "          To start immediately: Start-ScheduledTask -TaskName '$TaskName'" -ForegroundColor Green
    Write-Host "          To verify status:     Get-ScheduledTask -TaskName '$TaskName'" -ForegroundColor Green
} catch {
    Write-Error "Failed to register scheduled task: $_"
    exit 1
}
