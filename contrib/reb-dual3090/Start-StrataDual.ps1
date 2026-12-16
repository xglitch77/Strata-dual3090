# Start Strata dual-3090 (Qwen4-35B-A3B UD-Q6_K_XL, 512K context, all-cards tensor split) on http://127.0.0.1:8090/v1
$ErrorActionPreference = 'Stop'
$root = if ($env:STRATA_ROOT) { $env:STRATA_ROOT } else { 'C:\strata' }
$pidFile = "$root\runs\dual.pid"
$url = 'http://127.0.0.1:8090/v1/models'
$Host.UI.RawUI.WindowTitle = 'Strata dual-3090 (port 8090)'
function Test-Up { try { Invoke-RestMethod $url -TimeoutSec 3 | Out-Null; $true } catch { $false } }
if (Test-Up) { Write-Host 'Strata dual-3090 is already running on http://127.0.0.1:8090/v1' -ForegroundColor Green; Start-Sleep 5; exit 0 }
$free = nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits
Write-Host "GPU memory in use (MiB):`n$free"
foreach ($line in $free) { $i, $u = $line -split ',\s*'; if (($i -eq '1' -and [int]$u -gt 1000) -or ($i -eq '0' -and [int]$u -gt 2500)) {
    Write-Host "GPU $i already has $u MiB in use (LM Studio model loaded?). Unload it first, then run this again." -ForegroundColor Yellow; Read-Host 'Press Enter to close'; exit 1 } }
$env:CUDA_VISIBLE_DEVICES = '0,1'
$p = Start-Process -FilePath "$root\venv\Scripts\python.exe" -WorkingDirectory $root -WindowStyle Hidden -PassThru `
     -ArgumentList 'src\terminal\serve\server.py','--engine','strata','--config','runs\dual-q6-512k-vision.json','--port','8090','--no-api-key' `
     -RedirectStandardOutput "$root\runs\dual-server.out" -RedirectStandardError "$root\runs\dual-server.err"
Set-Content -Path $pidFile -Value $p.Id
Write-Host "Starting (server pid $($p.Id)); loading ~30 GB of weights onto both 3090s, about 1-3 minutes ..."
$t0 = Get-Date
while (-not (Test-Up)) {
    if ($p.HasExited) { Write-Host 'The server exited during start. Last lines:' -ForegroundColor Red; Get-Content "$root\runs\dual-server.err" -Tail 15; Read-Host 'Press Enter to close'; exit 1 }
    if (((Get-Date) - $t0).TotalMinutes -gt 15) { Write-Host 'Not ready after 15 minutes; stopping it.' -ForegroundColor Red; & "$root\launch\Stop-StrataDual.ps1" -Quiet; Read-Host 'Press Enter to close'; exit 1 }
    Start-Sleep 3
}
Write-Host ("Ready after {0:N0} s: http://127.0.0.1:8090/v1  (model qwen4-35b-a3b-q6kxl-dual3090-512k, images on via CPU vision)" -f ((Get-Date) - $t0).TotalSeconds) -ForegroundColor Green
Write-Host 'Chat UI: http://127.0.0.1:8090/   Stop it with the "Stop Strata Dual-3090" shortcut.'
Start-Sleep 8

