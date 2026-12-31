# STRATA_SOLO_KEEP: keep a solo MTP stream when a short side request arrives

Opt-in server policy for the dual RTX 3090 Qwen4-35B-A3B setup (`--batch 2`, MTP `--spec 4`, 1M context). Default is off: unset env keeps the previous scheduler.

## Problem

A lone request runs on the solo `GEN` path with solo MTP. Hermes fires short side requests (smart-approval checks, titles, memory/compaction passes) while that main chat is decoding. Today the server STOPs the solo request and re-admits it into a batch slot (`BGEN` of prompt + generated tokens). The main chat then loses solo MTP speed and shares windows until the side request finishes.

Engine constraint (`engine/src/split/tools/sfnx.cpp`): `solo()` runs `Session::generate` until DONE or STOP. During that decode the process does not admit a `BGEN`. `progress()` can `decode_step()` only while a prompt is being read, and only for slots that are already decoding. The front end sends `GEN` only when no slot is decoding. Solo MTP and batch windows are different execution paths.

## Why the side request does not run in the second slot beside solo MTP

That would be the better design if it were safe: main stays on solo MTP, side request uses the free batch slot, both make progress.

It is not feasible on this engine without a new mixed scheduler:

1. During solo decode the engine watches only `STOP`. A `BGEN` sits unread until `GEN` ends.
2. Admitting the side request therefore requires interrupting `generate()`. The only interrupt is STOP, which ends the solo stream.
3. Mixing `Session::generate` (solo MTP drafts) with `decode_step()` (batch windows) would be a new code path. Greedy output would have to be re-proved identical to running each request alone.
4. Pausing solo, running the side request, then resuming solo would serve the side request sooner, but the main SSE stream would stall for the side request's prefill and decode. This policy keeps the main stream uninterrupted.

The implemented policy queues the short side request and lets the main request finish on the solo path. Each request then runs as it would alone (solo `GEN` if it is alone when its turn comes). Greedy tokens match a lone run because the engine never switches kernels mid-request.

A later engine change could add a window-boundary yield that admits `BGEN` without ending solo MTP. That is out of scope here.

## Policy

`STRATA_SOLO_KEEP=<N>` (unset, `0`, `off`, `false`, `no`: disabled).

When enabled, a request on the solo path is **not** STOPped if **every** waiter is a short side request and none has waited longer than the cap.

A waiter is short when **prompt tokens < N or max_new < N**.

- Titles and smart-approval checks are short in both dimensions.
- Compaction / memory passes often send a long prompt with a bounded `max_tokens`. `max_new < N` still classifies those as side requests.
- A second full chat usually has a long prompt **and** a large `max_new`. Unset `max_tokens` becomes the remaining context (up to ~1M here), so that request is short only if its prompt is below N.
- Recommended starting value: `STRATA_SOLO_KEEP=1024`. Raise N if compaction calls use a larger `max_tokens`. If a compaction call leaves `max_tokens` unset, it looks like a long request and still preempts, same as today.

Natural yield points that already exist, and that this policy uses:

- The main request's DONE (or cancel). The waiter then takes the control lines.
- A later generate() leg of the same HTTP request (thinking wrap-up) releases the control lines between legs, so a waiter can run there too.

During solo **prefill**, a short waiter also does **not** `BYIELD` the read. Yielding would park the main prompt in a slot and take it off solo MTP before decode starts.

`STRATA_SOLO_KEEP_MAXWAIT_MS` (default **3000** when keep is on): if a short waiter has waited this long, fall back to today's STOP + batch admission so the side request is not starved by a very long generation. `0` or a negative value means no cap (wait until the solo request ends). Invalid values use the 3000 ms default.

Cancel / disconnect:

- Main cancel still sends STOP, drains DONE, then the waiter runs.
- Side cancel while queued leaves `_take_control`; the main solo stream never sees a waiter and keeps decoding.

Streaming: the main request is not STOPped, so its SSE tokens continue at solo cadence until DONE or the max-wait fallback.

## Tradeoffs

| | Default (`STRATA_SOLO_KEEP` unset) | Keep on, side finishes inside the cap | Keep on, cap expires |
|---|---|---|---|
| Main decode | STOP, batch slot, solo MTP lost until the side request ends | Uninterrupted solo MTP | STOP after the cap, then batch |
| Side TTFT | Low: admitted as soon as the solo request STOPs | Higher: waits for the rest of the main generation | About the cap, then today's admit path |
| Greedy output | Same tokens as running alone (batch path is already checked) | Same tokens as running alone (each request is a full `GEN`) | Same as default after fallback |
| Two long chats | Batch together | Still batch together (waiter is not short) | Same |

Cost of keep: side-request latency. Benefit: the long Hermes turn keeps solo MTP (~400 tok/s class on this rig) instead of dropping to shared batch windows for a `Say OK` title.

VRAM is unchanged: the second slot is already reserved by `--batch 2`. The side request simply does not occupy it until the main `GEN` ends.

## PowerShell A/B

Run on the dual-3090 box with the 1M server. Stop any server already on port 8090 first. The snippets talk to `http://127.0.0.1:8090`. They do not change GPU clocks or power limits. PowerShell 5.1: one command per line, no `&&`.

Measure two numbers:

- **main-stream stall ms**: largest gap between consecutive SSE content chunks on the long request after the side request is fired.
- **side-request TTFT ms**: time from sending `Say OK` until its first streamed token.

### Shared probe

Save as `C:\strata\runs\solo-keep-ab.ps1`:

```powershell
param(
    [string]$Base = "http://127.0.0.1:8090",
    [string]$Model = "qwen4-35b-a3b-q6kxl-dual3090-1m",
    [string]$StampFile = "$env:TEMP\strata-solo-keep-main.txt",
    [string]$SideFile = "$env:TEMP\strata-solo-keep-side.txt"
)

$ErrorActionPreference = "Stop"
Remove-Item $StampFile, $SideFile -ErrorAction SilentlyContinue

$streamFn = {
    param($Base, $Model, $Text, $MaxTokens, $OutFile, $FireAfter)
    $body = @{
        model = $Model
        messages = @(@{ role = "user"; content = $Text })
        max_tokens = $MaxTokens
        temperature = 0
        stream = $true
        enable_thinking = $false
    } | ConvertTo-Json -Depth 5
    $req = [System.Net.HttpWebRequest]::Create("$Base/v1/chat/completions")
    $req.Method = "POST"
    $req.ContentType = "application/json"
    $req.Timeout = 600000
    $bytes = [System.Text.Encoding]::UTF8.GetBytes($body)
    $req.ContentLength = $bytes.Length
    $s = $req.GetRequestStream(); $s.Write($bytes, 0, $bytes.Length); $s.Close()
    $resp = $req.GetResponse()
    $reader = New-Object System.IO.StreamReader($resp.GetResponseStream())
    $n = 0
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $first = $null
    while (($line = $reader.ReadLine()) -ne $null) {
        if ($line.StartsWith("data: ") -and $line -ne "data: [DONE]") {
            $json = $line.Substring(6) | ConvertFrom-Json
            $delta = $json.choices[0].delta.content
            if ($delta) {
                $n += 1
                if ($null -eq $first) { $first = $sw.Elapsed.TotalMilliseconds }
                Add-Content -Path $OutFile -Value ("{0:N3}" -f $sw.Elapsed.TotalMilliseconds)
                if ($FireAfter -gt 0 -and $n -eq $FireAfter) {
                    Set-Content -Path "$OutFile.fire" -Value "1"
                }
            }
        }
    }
    $reader.Close(); $resp.Close()
    if ($OutFile -like "*side*") {
        Set-Content -Path $OutFile -Value ("{0:N3}" -f $first)
    }
}

$long = "Write a 400-word explanation of how a batch scheduler differs from a solo decode path. Use plain sentences."
$main = [powershell]::Create().AddScript($streamFn).AddArgument($Base).AddArgument($Model).AddArgument($long).AddArgument(512).AddArgument($StampFile).AddArgument(12)
$mainHandle = $main.BeginInvoke()

$deadline = (Get-Date).AddSeconds(120)
while (-not (Test-Path "$StampFile.fire") -and (Get-Date) -lt $deadline) { Start-Sleep -Milliseconds 50 }
if (-not (Test-Path "$StampFile.fire")) { throw "long stream produced no tokens" }

$sideSw = [Diagnostics.Stopwatch]::StartNew()
& $streamFn $Base $Model "Say OK" 16 $SideFile 0
$sideTtft = [double](Get-Content $SideFile | Select-Object -First 1)
$sideWall = $sideSw.Elapsed.TotalMilliseconds

$main.EndInvoke($mainHandle) | Out-Null
$main.Dispose()

$stamps = @(Get-Content $StampFile | ForEach-Object { [double]$_ })
$fireAt = $stamps[11]
$after = @($stamps | Where-Object { $_ -ge $fireAt })
$stall = 0
for ($i = 1; $i -lt $after.Count; $i++) {
    $gap = $after[$i] - $after[$i - 1]
    if ($gap -gt $stall) { $stall = $gap }
}
"main-stream stall {0:N0} ms; side TTFT {1:N0} ms; side wall {2:N0} ms" -f $stall, $sideTtft, $sideWall
Remove-Item "$StampFile.fire" -ErrorAction SilentlyContinue
```

The long request asks for 512 tokens so it is still decoding when `Say OK` (`max_tokens` 16) arrives. `enable_thinking: false` keeps the measurement on the answer tokens.

### A: default (flag unset)

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File C:\strata\launch\Stop-StrataDual.ps1
Remove-Item Env:STRATA_SOLO_KEEP -ErrorAction SilentlyContinue
Remove-Item Env:STRATA_SOLO_KEEP_MAXWAIT_MS -ErrorAction SilentlyContinue
powershell -NoProfile -ExecutionPolicy Bypass -File C:\strata\launch\Start-StrataDual-1M.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File C:\strata\runs\solo-keep-ab.ps1
```

Wait until the start script prints `Ready` before running the probe.

Expect: the side request is admitted quickly (low TTFT). The main stream shows a stall while the server STOPs solo `GEN`, re-reads the prefix into a batch slot, and shares windows until `Say OK` finishes. The engine log's `tok/s` line for the main request drops versus a lone run.

### B: keep on

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File C:\strata\launch\Stop-StrataDual.ps1
$env:STRATA_SOLO_KEEP = "1024"
$env:STRATA_SOLO_KEEP_MAXWAIT_MS = "3000"
powershell -NoProfile -ExecutionPolicy Bypass -File C:\strata\launch\Start-StrataDual-1M.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File C:\strata\runs\solo-keep-ab.ps1
```

Wait until the start script prints `Ready` before running the probe. `Start-StrataDual-1M.ps1` uses `Start-Process`, which inherits the current environment, so set the variables in the same PowerShell session before starting.

Expect: main-stream stall stays near the normal inter-token gap (solo MTP). The launcher redirects server stdout to `C:\strata\runs\dual-1m-server.out`, which should contain `solo-keep: a short side request is waiting`. Side TTFT is roughly the remaining main generation time, unless that remainder exceeds 3000 ms, in which case the log prints the max-wait fallback and the numbers move back toward A.

Repeat A and B several times. Compare greedy text of the long request with a lone run of the same prompt (`temperature` 0): the strings must match.

### What this implementation pass could not measure

This change was implemented and tested with the Python fake engine (no GPU). Dual 3090 stall and TTFT numbers have to be collected on the Windows rig with the procedure above.

## Tests

```text
cd terminal
python -m unittest serve.test_solo_keep serve.test_admit_order serve.test_parallel_yield serve.test_control_notify -v
```

`serve.test_solo_keep` covers the short-request rule, default STOP+batch, keep with two `GEN`s and matching lone-run text, long-waiter preemption, max-wait fallback, and cancel of either request.
