# Registers a Windows Task Scheduler job that runs the guardian every 5 minutes.
# The guardian relaunches any supervisor that died (low memory, crash, closed terminal,
# reboot) while its job was still unfinished. Task Scheduler is part of the OS, so the
# guardian itself is always started again on the next tick.
#
#   powershell -ExecutionPolicy Bypass -File scripts\install_guardian.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\install_guardian.ps1 -Remove
param(
    [string]$Python = "",
    [int]$Minutes = 5,
    [switch]$Remove
)
$TaskName = "reconsider-guardian"
if ($Remove) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
    Write-Output "removed $TaskName"
    exit 0
}
$Repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not $Python) {
    $venv = Join-Path $Repo ".venv\Scripts\pythonw.exe"
    if (Test-Path $venv) { $Python = $venv } else { $Python = (Get-Command pythonw.exe).Source }
}
# pythonw: no console window flashes every few minutes
$Action = New-ScheduledTaskAction -Execute $Python -Argument "-m reconsider.supervise guardian" -WorkingDirectory $Repo
$Trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) `
    -RepetitionInterval (New-TimeSpan -Minutes $Minutes) -RepetitionDuration (New-TimeSpan -Days 3650)
$Logon = New-ScheduledTaskTrigger -AtLogOn -User "$env:USERDOMAIN\$env:USERNAME"
$Settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Minutes 2) -MultipleInstances IgnoreNew
$Principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited
try {
    Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger @($Trigger, $Logon) -Settings $Settings `
        -Principal $Principal -Description "Relaunch dead reconsider supervisors" -Force -ErrorAction Stop | Out-Null
} catch {
    # some machines only let a normal user register time triggers
    Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Trigger -Settings $Settings `
        -Principal $Principal -Description "Relaunch dead reconsider supervisors" -Force -ErrorAction Stop | Out-Null
    Write-Output "note: logon trigger not allowed without admin; using the 5-minute trigger only"
}
Write-Output "registered $TaskName every $Minutes min: $Python -m reconsider.supervise guardian (in $Repo)"
