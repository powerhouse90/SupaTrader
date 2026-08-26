# Windows Task Scheduler Auto-Startup Installer for SupaTrader
$repoDir = Split-Path -Parent $PSScriptRoot
$vbsScript = Join-Path $PSScriptRoot "run_background.vbs"
$taskName = "SupaTraderBackgroundService"

Write-Host "Registering $taskName with Windows Task Scheduler on Startup..." -ForegroundColor Cyan

$action = New-ScheduledTaskAction -Execute "wscript.exe" -Argument ""$vbsScript""
$trigger = New-ScheduledTaskTrigger -AtLogOn
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)

Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $trigger -Settings $settings -Description "SupaTrader Autonomous Quantitative Trading Background Service" -Force

Write-Host "✅ SupaTrader Auto-Startup Service Successfully Registered!" -ForegroundColor Green
Write-Host "The service will launch automatically on Windows login and run silently in the background."