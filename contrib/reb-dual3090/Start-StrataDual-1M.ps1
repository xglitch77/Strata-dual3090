# Start the 1M-context copy of Strata dual-3090 (patched exe, Qwen4-35B-A3B UD-Q6_K, 1,048,576 context) on http://127.0.0.1:8090/v1
# Same port as the normal 512K setup, so only one can run at a time. Uses the same runs\dual.pid, so Stop-StrataDual.ps1 stops it.
# The default config is runs\dual-q6-1m-vision.json (GPU vision). Copy dual-q6-1m-vision-cpu.json over that file to fall back to CPU vision.
$ErrorActionPreference = 'Stop'
$root = if ($env:STRATA_ROOT) { $env:STRATA_ROOT } else { 'C:\strata' }
$pidFile = "$root\runs\dual.pid"
$port = 8090
$model = 'qwen4-35b-a3b-q6kxl-dual3090-1m'
$url = "http://127.0.0.1:$port/v1/models"
$configPath = "$root\runs\dual-q6-1m-vision.json"
$Host.UI.RawUI.WindowTitle = 'Strata dual-3090 1M (port 8090)'
function Get-Served { try { @((Invoke-RestMethod $url -TimeoutSec 3).data | ForEach-Object { $_.id }) } catch { $null } }
function Test-Up { $s = Get-Served; $s -and ($s -contains $model) }
function Get-VisionMode {
    try {
        $cfg = Get-Content $configPath -Raw | ConvertFrom-Json
        if ($cfg.vision -and $cfg.vision.gpu) { return 'GPU vision' }
        if ($cfg.vision) { return 'CPU vision' }
        return 'images off'
    } catch { return 'vision mode unknown' }
}
$s = Get-Served
if ($s) {
    if ($s -contains $model) { Write-Host "Strata 1M is already running on http://127.0.0.1:$port/v1" -ForegroundColor Green; Start-Sleep 5; exit 0 }
    Write-Host "Another Strata ($($s -join ', ')) is running on port $port. Stop it first with the ""Stop Strata Dual-3090"" shortcut." -ForegroundColor Yellow; Read-Host 'Press Enter to close'; exit 1
}
$free = nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits
Write-Host "GPU memory in use (MiB):`n$free"
foreach ($line in $free) { $i, $u = $line -split ',\s*'; if (($i -eq '1' -and [int]$u -gt 1000) -or ($i -eq '0' -and [int]$u -gt 2500)) {
    Write-Host "GPU $i already has $u MiB in use (LM Studio model loaded?). Unload it first, then run this again." -ForegroundColor Yellow; Read-Host 'Press Enter to close'; exit 1 } }
$env:CUDA_VISIBLE_DEVICES = '0,1'
# Server reads this at import: a new prompt of at most 256 tokens goes before longer queued prefills.
$env:STRATA_ADMIT_SHORT_FIRST = '256'
$p = Start-Process -FilePath "$root\venv\Scripts\python.exe" -WorkingDirectory $root -WindowStyle Hidden -PassThru `
     -ArgumentList 'src\terminal\serve\server.py','--engine','strata','--config','runs\dual-q6-1m-vision.json','--host','127.0.0.1','--port',"$port",'--no-api-key' `
     -RedirectStandardOutput "$root\runs\dual-1m-server.out" -RedirectStandardError "$root\runs\dual-1m-server.err"
Set-Content -Path $pidFile -Value $p.Id
Write-Host "Starting 1M copy (server pid $($p.Id)); loading ~30 GB of weights onto both 3090s, about 1-3 minutes ..."
$t0 = Get-Date
while (-not (Test-Up)) {
    if ($p.HasExited) { Write-Host 'The server exited during start. Last lines:' -ForegroundColor Red; Get-Content "$root\runs\dual-1m-server.err" -Tail 15; Get-Content "$root\runs\dual-q6-1m.log" -Tail 15; Read-Host 'Press Enter to close'; exit 1 }
    if (((Get-Date) - $t0).TotalMinutes -gt 15) { Write-Host 'Not ready after 15 minutes; stopping it.' -ForegroundColor Red; & "$root\launch\Stop-StrataDual.ps1" -Quiet; Read-Host 'Press Enter to close'; exit 1 }
    Start-Sleep 3
}
$visionMode = Get-VisionMode
Write-Host ("Ready after {0:N0} s: http://127.0.0.1:$port/v1  (model $model, 1,048,576 context, images on via $visionMode)" -f ((Get-Date) - $t0).TotalSeconds) -ForegroundColor Green
Write-Host "Chat UI: http://127.0.0.1:$port/   Stop it with the ""Stop Strata Dual-3090"" shortcut."
Start-Sleep 8
