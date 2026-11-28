# Start, stop, restart or check the local Anarlog speech-to-text server.
# Usage: service.ps1 start|stop|restart|status|enable-autostart|disable-autostart
param(
    [ValidateSet('start', 'stop', 'restart', 'status', 'enable-autostart', 'disable-autostart')]
    [string]$Action = 'status'
)

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$pythonw = Join-Path $root '.venv\Scripts\pythonw.exe'
$script = Join-Path $root 'server.py'
$config = Get-Content (Join-Path $root 'config.json') -Raw | ConvertFrom-Json
$healthUrl = "http://$($config.host):$($config.port)/health"
$shortcut = Join-Path ([Environment]::GetFolderPath('Startup')) 'Anarlog Local STT.lnk'

function Get-ServerProcess {
    # Matched on the script path so an unrelated Python process is never touched.
    Get-CimInstance Win32_Process -Filter "Name='pythonw.exe' or Name='python.exe'" |
        Where-Object { $_.CommandLine -and $_.CommandLine.Contains($script) }
}

function Get-Health {
    try { Invoke-RestMethod $healthUrl -TimeoutSec 2 } catch { $null }
}

function Start-Server {
    if (Get-ServerProcess) { Write-Host 'Already running.'; return }
    Start-Process -FilePath $pythonw -ArgumentList "`"$script`"" -WorkingDirectory $root -WindowStyle Hidden
    foreach ($i in 1..40) {
        Start-Sleep -Milliseconds 500
        if (Get-Health) { Write-Host "Started. Listening on $($config.host):$($config.port)."; return }
    }
    Write-Host "Did not answer on $healthUrl within 20 seconds. See logs\server.log."
}

function Stop-Server {
    $procs = @(Get-ServerProcess)
    if ($procs.Count -eq 0) { Write-Host 'Not running.'; return }
    foreach ($p in $procs) { Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue }
    Write-Host 'Stopped.'
}

switch ($Action) {
    'start' { Start-Server }
    'stop' { Stop-Server }
    'restart' { Stop-Server; Start-Sleep -Seconds 1; Start-Server }
    'status' {
        $health = Get-Health
        if ($health) {
            $mb = [int]((Get-ServerProcess | ForEach-Object { (Get-Process -Id $_.ProcessId -ErrorAction SilentlyContinue).WorkingSet64 } | Measure-Object -Sum).Sum / 1MB)
            Write-Host "Running on $($config.host):$($config.port). Live engine: $($health.live_backend). Models loaded: $($health.models_loaded). Active sessions: $($health.active_sessions). Memory: $mb MB."
        }
        elseif (Get-ServerProcess) { Write-Host 'Process exists but is not answering yet.' }
        else { Write-Host 'Not running.' }
        if (Test-Path $shortcut) { Write-Host 'Starts automatically at sign-in: yes.' } else { Write-Host 'Starts automatically at sign-in: no.' }
    }
    'enable-autostart' {
        $link = (New-Object -ComObject WScript.Shell).CreateShortcut($shortcut)
        $link.TargetPath = $pythonw
        $link.Arguments = "`"$script`""
        $link.WorkingDirectory = $root
        $link.Description = 'Local speech-to-text server for Anarlog'
        $link.Save()
        Write-Host "Autostart enabled: $shortcut"
    }
    'disable-autostart' {
        if (Test-Path $shortcut) { Remove-Item $shortcut -Confirm:$false }
        Write-Host 'Autostart disabled.'
    }
}
