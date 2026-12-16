# Stop Strata dual-3090: ends the server and its engine process, freeing both GPUs
param([switch]$Quiet)
$root = if ($env:STRATA_ROOT) { $env:STRATA_ROOT } else { 'C:\strata' }
$pidFile = "$root\runs\dual.pid"
function Stop-Tree([int]$id) { Get-CimInstance Win32_Process -Filter "ParentProcessId=$id" | ForEach-Object { Stop-Tree $_.ProcessId }; Stop-Process -Id $id -Force -ErrorAction SilentlyContinue }
$n = 0
if (Test-Path $pidFile) { $id = [int](Get-Content $pidFile); if (Get-Process -Id $id -ErrorAction SilentlyContinue) { Stop-Tree $id; $n++ }; Remove-Item $pidFile -Force }
# any engine left behind by a crashed server
Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'strata-split-2.exe' -or ($_.Name -eq 'strata-vision.exe' -and $_.ExecutablePath -like "$root\*") } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue; $n++ }
Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like '*dual-q6-*.json*' } | ForEach-Object { Stop-Tree $_.ProcessId; $n++ }
if (-not $Quiet) { if ($n) { Write-Host 'Strata dual-3090 stopped; GPUs freed.' -ForegroundColor Green } else { Write-Host 'Strata dual-3090 was not running.' }; Start-Sleep 3 }

