<#
    Register a ONE-OFF task that prepares the calibration labelling sheet.

    Deliberately separate from register_tasks.ps1. That script defines the
    pipeline's standing schedule; this is a single dated errand that gets
    removed once it has run, and mixing the two would leave a one-off
    sitting in the permanent schedule long after it stopped meaning
    anything.

    Fires Saturday 2026-08-22 at 13:30 - after the 12:00 daily collection
    has finished, so the sheet is drawn from a corpus that includes that
    morning's articles. Runs scripts\prepare_calibration.cmd, which
    refreshes the screened corpus and then draws the 176-article sample.

    StartWhenAvailable, for the same reason the pipeline tasks use it: if
    the laptop is closed at 13:30 the job runs when it next wakes, rather
    than being lost.

    Usage:
        powershell -ExecutionPolicy Bypass -File scripts\register_calibration_task.ps1
        powershell -ExecutionPolicy Bypass -File scripts\register_calibration_task.ps1 -Unregister
#>

param(
    [switch]$Unregister,
    [datetime]$RunAt = "2026-08-22 13:30"
)

$ErrorActionPreference = "Stop"

$ProjectDir = Split-Path -Parent $PSScriptRoot
$Wrapper    = Join-Path $ProjectDir "scripts\prepare_calibration.cmd"
$TaskName   = "GenAI Pipeline - Calibration Sheet (one-off)"

if ($Unregister) {
    if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
        Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
        Write-Host "Removed: $TaskName"
    } else {
        Write-Host "Not registered: $TaskName"
    }
    return
}

if (-not (Test-Path $Wrapper)) {
    throw "Wrapper not found at $Wrapper"
}

if ($RunAt -lt (Get-Date)) {
    throw "RunAt ($RunAt) is in the past. Pass -RunAt with a future date."
}

$settings = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -DontStopIfGoingOnBatteries `
    -AllowStartIfOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Hours 2) `
    -MultipleInstances IgnoreNew

$principal = New-ScheduledTaskPrincipal `
    -UserId "$env:USERDOMAIN\$env:USERNAME" `
    -LogonType Interactive `
    -RunLevel Limited

$action = New-ScheduledTaskAction `
    -Execute $Wrapper `
    -WorkingDirectory $ProjectDir

$trigger = New-ScheduledTaskTrigger -Once -At $RunAt

if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
}

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $action `
    -Trigger $trigger `
    -Settings $settings `
    -Principal $principal `
    -Description "One-off: refresh the screened corpus and draw the 176-article calibration sample." | Out-Null

Write-Host "Registered: $TaskName"
Write-Host "Runs once at $RunAt"
Write-Host ""
Write-Host "The sheet will appear in tests\validation\calib_sheet_<stamp>.csv"
Write-Host ""
Write-Host "Remove it afterwards with:"
Write-Host "  powershell -ExecutionPolicy Bypass -File scripts\register_calibration_task.ps1 -Unregister"
