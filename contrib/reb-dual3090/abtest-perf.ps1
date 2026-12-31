# Dual-3090 performance A/B helper. PowerShell 5.1. No secrets.
# Does not start or stop the server unless you pass -Start / -Stop.
# Does not change GPU clocks, power, fans, or firmware.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File abtest-perf.ps1
#   powershell -NoProfile -ExecutionPolicy Bypass -File abtest-perf.ps1 -Greedy
#   powershell -NoProfile -ExecutionPolicy Bypass -File abtest-perf.ps1 -SideRequest
#
# Full matrix: docs/PERFORMANCE_REVIEW.md

param(
    [switch]$Greedy,
    [switch]$SideRequest,
    [switch]$Vram,
    [string]$Root = $(if ($env:STRATA_ROOT) { $env:STRATA_ROOT } else { 'C:\strata' }),
    [string]$Model = 'qwen4-35b-a3b-q6kxl-dual3090-1m',
    [int]$Port = 8090
)

$ErrorActionPreference = 'Stop'
$url = "http://127.0.0.1:$Port/v1/chat/completions"
$models = "http://127.0.0.1:$Port/v1/models"

function Show-Matrix {
    Write-Host 'Dual-3090 A/B matrix (hypothesis until measured on this box)'
    Write-Host 'Keep FNX_PF_ROWS=2048 unless a VRAM check passes. Need >= 200 MB free per card after vision is up.'
    Write-Host ''
    Write-Host 'H   second short request during a main chat     hitch / STOP+BGEN'
    Write-Host 'R   reasoning_effort low vs medium              thinking tokens + quality'
    Write-Host 'Q   FNX_PF_QSA_ROWS=128                         VRAM + prefill + greedy equality'
    Write-Host 'Q4k FNX_PF_ROWS=4096 only after Q frees VRAM    abort if free < 200 MB'
    Write-Host 'G   FNX_PRECAP=1 then FNX_BATCH_DRAFT=1         batched decode + VRAM'
    Write-Host 'S   FNX_SHORT_PF_MAX=256                        TTFT at 160-255 tokens'
    Write-Host 'A   STRATA_ADMIT_SHORT_FIRST=256                side-request TTFT'
    Write-Host 'L   engine log: PLE/embed locked                prefill'
    Write-Host 'C   conversation-cache-mib 10240 vs 16384       host RAM / switch time'
    Write-Host ''
    Write-Host 'Rejected: FNX_ONEHOP=2  --spec 6/8  FNX_PFX_ATTN_I8=1  NVLink  FNX_KV8=0 at 1M'
    Write-Host "Config copy: $Root\runs\dual-q6-1m-vision.json"
    Write-Host "Log:         $Root\runs\dual-q6-1m.log"
}

function Assert-Up {
    $ids = @((Invoke-RestMethod $models -TimeoutSec 5).data | ForEach-Object { $_.id })
    if ($ids -notcontains $Model) { throw "server on port $Port is not serving $Model" }
}

function Invoke-Greedy([string]$Prompt, [int]$MaxTokens) {
    $body = @{
        model = $Model
        messages = @(@{ role = 'user'; content = $Prompt })
        max_tokens = $MaxTokens
        temperature = 0
        reasoning_effort = 'none'
    } | ConvertTo-Json -Compress -Depth 5
    $r = Invoke-RestMethod $url -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 600
    return $r.choices[0].message.content
}

Show-Matrix

if ($Vram) {
    nvidia-smi --query-gpu=index,memory.used,memory.total,memory.free --format=csv
}

if ($Greedy) {
    Assert-Up
    $text = Invoke-Greedy 'List the first 12 Fibonacci numbers, comma separated.' 64
    Write-Host 'GREEDY_CONTENT_BEGIN'
    Write-Host $text
    Write-Host 'GREEDY_CONTENT_END'
}

if ($SideRequest) {
    Assert-Up
    # Two overlapping requests: a longer greedy decode, then a short side call.
    $long = @{
        model = $Model
        messages = @(@{ role = 'user'; content = 'Write the integers 1 to 80, comma separated.' })
        max_tokens = 200
        temperature = 0
        reasoning_effort = 'none'
        stream = $false
    } | ConvertTo-Json -Compress -Depth 5
    $short = @{
        model = $Model
        messages = @(@{ role = 'user'; content = 'Say OK.' })
        max_tokens = 8
        temperature = 0
        reasoning_effort = 'none'
        stream = $false
    } | ConvertTo-Json -Compress -Depth 5
    $t0 = Get-Date
    $job = Start-Job -ScriptBlock {
        param($u, $b)
        Invoke-RestMethod $u -Method Post -ContentType 'application/json' -Body $b -TimeoutSec 600
    } -ArgumentList $url, $long
    Start-Sleep -Milliseconds 400
    $t1 = Get-Date
    $side = Invoke-RestMethod $url -Method Post -ContentType 'application/json' -Body $short -TimeoutSec 600
    $t2 = Get-Date
    $main = Receive-Job $job -Wait
    Remove-Job $job
    $t3 = Get-Date
    Write-Host ("side_s={0:N3} main_s={1:N3}" -f ($t2 - $t1).TotalSeconds, ($t3 - $t0).TotalSeconds)
    Write-Host ('side_content=' + $side.choices[0].message.content)
    Write-Host ('main_content_prefix=' + (($main.choices[0].message.content) -replace '\s+', ' ').Substring(0, [Math]::Min(80, $main.choices[0].message.content.Length)))
}
