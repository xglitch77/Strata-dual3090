# FNX_IDX_ONCE: convert QSA indexer weights once per layer per prefill pass

Opt-in: `FNX_IDX_ONCE=1`. Unset or `0`, the engine converts the indexer weights on every 2048-row chunk, as before.

Target: Strata Dual RTX 3090, Qwen4-35B-A3B UD-Q6_K, 1,048,576 context, `FNX_PF_ROWS=2048`. The change is VRAM-neutral: it reuses the existing `p.widx` scratch and allocates nothing.

## What was repeating

On every attention layer (`(l+1)%4==0`, 10 layers on Qwen4-35B) of every prefill chunk, `engine/src/split/src/prefill.cu` ran:

1. `k_bf16_f32` over `idx_wq` (512 × N) and `idx_wk` (128 × N)
2. `cublasSgemm` of those f32 weights against the chunk's `mixed` rows

The MTP draft layer did the same conversion on every chunk of the draft loop. The bf16 weights do not change between chunks. Only the activations do.

Qwen4-35B: `N=2048`, `qsa_rows()=640`. One conversion writes `640 × 2048 × 4 = 5 MiB` into `p.widx`. That buffer is already allocated for the prompt path.

## Approach chosen: (a) convert once into the existing scratch

A pass runs **every chunk's attention half of layer `l`**, then every chunk's FFN half, then the next layer. `p.widx` is written only by those two `k_bf16_f32` launches and read only by the following `pf_sgemm`. Nothing else in the pass touches it. Chunks of one layer share the card stream `b.st`, so chunk `j+1` cannot read `p.widx` until chunk `j`'s GEMM has been issued, and chunk `j==0`'s conversion is issued before any later chunk of that layer.

With `FNX_IDX_ONCE=1`:

- trunk: convert on chunk `j==0` of the layer; later chunks of the same pass reuse `p.widx`
- draft: convert on the first draft chunk of the pass; later draft chunks reuse `p.widx`
- the next layer, the next pass, and the next request convert again on their own first chunk

`p.widx` may live in the recurrent snapshot block, which decode reuses after the prompt read. That is why the cache is **not** kept across requests: each new pass starts at `j==0` and converts again.

Default `FNX_PF_PASS` on this dual-3090 config is 2 (because `FNX_PF_ROWS` is set by hand). A 2-chunk pass therefore drops from 2 conversions per attention layer to 1. A longer pass (`FNX_PF_PASS=4`) drops 3 of 4.

### Why not (b) or (c)

**(b) bf16 GEMM, skip conversion.** bf16→f32 is exact (`y = bits << 16`), so the mathematical weights match. `cublasSgemm` on those f32 values and a bf16×f32 (or bf16×bf16) GEMM do not share a guaranteed reduction order, tile shape, or instruction mix. That is not bit-exact versus the current path, so it is not this flag.

**(c) fuse conversion into the GEMM load.** A custom kernel would also change accumulation order versus `cublasSgemm`. Same bit-exact problem, and it would be a new GEMM, not a reuse of the existing scratch.

Persistent per-layer f32 copies (10 trunk layers + draft) would cost about `11 × 5 MiB ≈ 55 MiB` per card. That is ruled out: after GPU vision each 3090 has only ~200 MB free.

## Expected effect

Prefill tok/s on long prompts. Short prompts of at most `FNX_SHORT_PF_MAX` (default 128) take the graph `window()` path and never hit this conversion.

The work removed is small next to the rest of a 2048-row chunk: two kernel launches and ~7.5 MiB of weight traffic per skipped conversion (2.5 MiB bf16 read + 5 MiB f32 write). On a 2-chunk pass that is 10 trunk layers + 1 draft layer skipped once per pass. Expect a small prefill gain that grows with prompt length and with chunks per pass. Decode is unchanged. No speed number is claimed here: this VM has no GPU.

Linux compile of `strata-split-2` for `sm_86` with CUDA 13.3 succeeded (`CMAKE_CUDA_ARCHITECTURES=86`, `STRATA_SPLIT_Q4=ON`). The Windows MSVC rebuild on the dual-3090 box is the A/B below.

VRAM delta: **~0**. `p.widx` stays the same 5 MiB scratch. No new device allocation.

## Bit-exact argument

`k_bf16_f32` is a pure function of the bf16 weights:

```text
y[e] = uint_as_float(x[e] << 16)
```

The weights are immutable after load. With the flag on, chunk `j==0` writes the same f32 values the old path wrote on every chunk. Later chunks of that layer read those same values. `pf_sgemm` is the same `cublasSgemm` call, with the same activations it would have had. Later kernels see the same `yidx`. Therefore greedy output bytes match the flag-off path.

The conversion is skipped only when `j>0` inside the current pass. A one-chunk pass (`j` never exceeds 0) is identical to the old path even with the flag on.

## PowerShell A/B (Windows 11, 2× RTX 3090)

Rebuild the split engine after pulling this change (`contrib/reb-dual3090/build_split.bat`). Keep the 1M GPU-vision config. Stop any server on port 8090 first.

Use prompts longer than 128 tokens so the batched prefill path runs. `FNX_PF_TIMING=1` writes `session read: ... prefill=...` and `prefill pass at ...` lines to `C:\strata\runs\dual-q6-1m.log`.

```powershell
$root = if ($env:STRATA_ROOT) { $env:STRATA_ROOT } else { 'C:\strata' }
$model = 'qwen4-35b-a3b-q6kxl-dual3090-1m'
$url = 'http://127.0.0.1:8090/v1/chat/completions'

function Stop-Strata { powershell -NoProfile -ExecutionPolicy Bypass -File "$root\launch\Stop-StrataDual.ps1" }
function Start-Strata {
    powershell -NoProfile -ExecutionPolicy Bypass -File "$root\launch\Start-StrataDual-1M.ps1"
}

function Invoke-Greedy([string]$prompt, [int]$maxTokens = 64) {
    $body = @{
        model = $model
        messages = @(@{ role = 'user'; content = $prompt })
        max_tokens = $maxTokens
        temperature = 0
    } | ConvertTo-Json -Depth 5 -Compress
    (Invoke-RestMethod $url -Method Post -ContentType 'application/json' -Body $body).choices[0].message.content
}

# ~10K and ~100K token prompts: repeat a short sentence. Adjust the repeat count until
# the engine log's session-read n= is near 10000 and 100000.
$p10k  = ('The quick brown fox jumps over the lazy dog. ' * 800)
$p100k = ('The quick brown fox jumps over the lazy dog. ' * 8000)

# --- A: flag off (default) ---
Stop-Strata
Remove-Item Env:FNX_IDX_ONCE -ErrorAction SilentlyContinue
$env:FNX_PF_TIMING = '1'
$env:FNX_SHORT_PF_MAX = '0'
Start-Strata
nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv
$a10  = Invoke-Greedy $p10k 32
$a100 = Invoke-Greedy $p100k 32
Select-String -Path "$root\runs\dual-q6-1m.log" -Pattern 'session read:|prefill pass at' | Select-Object -Last 12
nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv

# --- B: flag on ---
Stop-Strata
$env:FNX_IDX_ONCE = '1'
$env:FNX_PF_TIMING = '1'
$env:FNX_SHORT_PF_MAX = '0'
Start-Strata
nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv
$b10  = Invoke-Greedy $p10k 32
$b100 = Invoke-Greedy $p100k 32
Select-String -Path "$root\runs\dual-q6-1m.log" -Pattern 'session read:|prefill pass at' | Select-Object -Last 12
nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv

# greedy byte-compare
if ($a10 -cne $b10) { throw '10K greedy outputs differ' }
if ($a100 -cne $b100) { throw '100K greedy outputs differ' }
'greedy outputs match'

# VRAM: free MiB after load should stay at or above the 200 MB floor on each card, flag on or off.
# Prefill ms: compare the prefill= field of the session-read lines at ~10K and ~100K tokens.
```

`Start-StrataDual-1M.ps1` launches the server as a child; the engine inherits the process environment, and the JSON `env` block does not set `FNX_IDX_ONCE`, so `$env:FNX_IDX_ONCE = '1'` before start is enough. To pin the flag in the run config instead, add `"FNX_IDX_ONCE": "1"` under `"env"` in `runs\dual-q6-1m-vision.json`. Leave it unset for the default path.

Compare `prefill=` milliseconds (or tok/s = prompt tokens / prefill seconds) across A and B at both lengths. Confirm `nvidia-smi` free memory is unchanged within noise.

## Risks

- If a later change writes `p.widx` between chunks of one layer, reuse would be wrong. Today only the indexer conversion writes it.
- `p.widx` can alias the snapshot block. Decode after the prompt may overwrite it; the next prefill converts on `j==0`, so that is safe.
- The gain is small if a pass has only one chunk (short tail, or `FNX_PF_PASS=1`).
- This flag does not change decode, vision, or the short-window path.
