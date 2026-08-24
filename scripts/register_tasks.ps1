<#
    Register the pipeline's scheduled tasks with Windows Task Scheduler.

    Two tasks are created:
      GenAI Pipeline - Daily    collectors + scraper, every day
      GenAI Pipeline - Weekly   the analysis, once a week

    Re-running this script updates the existing tasks rather than adding
    duplicates, so changing a time means editing the variables below and
    running it again.

    Both tasks use -StartWhenAvailable, which tells Windows to run a missed
    job as soon as the machine is next awake. Without it, a closed laptop at
    the scheduled moment means that day's NewsAPI allowance is simply lost.

    Usage:
        powershell -ExecutionPolicy Bypass -File scripts\register_tasks.ps1
        powershell -ExecutionPolicy Bypass -File scripts\register_tasks.ps1 -Unregister
#>

param(
    [switch]$Unregister,
    [string]$DailyTime  = "12:00",
    [string]$WeeklyTime = "12:30",
    [string]$WeeklyDay  = "Monday"
)

$ErrorActionPreference = "Stop"

$ProjectDir  = Split-Path -Parent $PSScriptRoot
$Wrapper     = Join-Path $ProjectDir "run_pipeline.cmd"
$DailyTask   = "GenAI Pipeline - Daily"
$WeeklyTask  = "GenAI Pipeline - Weekly"

if ($Unregister) {
    foreach ($name in @($DailyTask, $WeeklyTask)) {
        if (Get-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue) {
            Unregister-ScheduledTask -TaskName $name -Confirm:$false
            Write-Host "Removed: $name"
        }
    }
    return
}

if (-not (Test-Path $Wrapper)) {
    throw "Wrapper not found at $Wrapper"
}

# StartWhenAvailable catches up missed runs; the execution time limit stops
# a hung scrape from blocking the following day's run.
#
# WakeToRun was added on 2026-08-24 after both tasks failed silently. The
# machine was asleep at 11:00 and 11:30, so neither ran; StartWhenAvailable
# then fired both together at 11:55:23, the instant the machine came back,
# and both were killed within moments with STATUS_CONTROL_C_EXIT
# (0xC000013A) before Python had even opened its log file. Nothing was
# collected and nothing was written to say so.
#
# StartWhenAvailable alone means a missed run is retried at the least
# stable moment there is - during a power transition, competing with
# whatever else the machine is doing as it resumes. Waking the machine at
# the scheduled time avoids the race rather than recovering from it, and
# the catch-up behaviour stays as a second line of defence.
$settings = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -WakeToRun `
    -DontStopIfGoingOnBatteries `
    -AllowStartIfOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Hours 3) `
    -MultipleInstances IgnoreNew

# Run as the logged-in user so the task inherits the same file permissions
# and OneDrive access as a normal terminal session.
$principal = New-ScheduledTaskPrincipal `
    -UserId "$env:USERDOMAIN\$env:USERNAME" `
    -LogonType Interactive `
    -RunLevel Limited

$tasks = @(
    @{
        Name    = $DailyTask
        Group   = "daily"
        Trigger = New-ScheduledTaskTrigger -Daily -At $DailyTime
        Desc    = "Collect AI news from NewsAPI and Google News, then scrape new articles."
    },
    @{
        Name    = $WeeklyTask
        Group   = "weekly"
        Trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek $WeeklyDay -At $WeeklyTime
        Desc    = "Run the weekly analysis over the last seven days of scraped articles."
    }
)

foreach ($task in $tasks) {
    $action = New-ScheduledTaskAction `
        -Execute $Wrapper `
        -Argument $task.Group `
        -WorkingDirectory $ProjectDir

    if (Get-ScheduledTask -TaskName $task.Name -ErrorAction SilentlyContinue) {
        Unregister-ScheduledTask -TaskName $task.Name -Confirm:$false
    }

    Register-ScheduledTask `
        -TaskName $task.Name `
        -Action $action `
        -Trigger $task.Trigger `
        -Settings $settings `
        -Principal $principal `
        -Description $task.Desc | Out-Null

    Write-Host "Registered: $($task.Name)"
}

Write-Host ""
Write-Host "Daily  : every day at $DailyTime"
Write-Host "Weekly : every $WeeklyDay at $WeeklyTime"
Write-Host ""
Write-Host "Run one now to test:"
Write-Host "  Start-ScheduledTask -TaskName '$DailyTask'"
