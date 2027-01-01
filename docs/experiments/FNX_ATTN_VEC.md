# FNX_ATTN_VEC: 16-byte int8 K/V loads in decode attention

Engine default: off. Unset or `0`, decode still runs `k_attn_part`. The flag is read once at engine start (`env_flag`, same as the other `FNX_*` switches). Restart the server after changing it. CUDA graphs capture whichever kernel was selected at warmup.

The dual RTX 3090 1M configs (`contrib/reb-dual3090/dual-q6-1m-vision.json` and the CPU / XL fallbacks) set `FNX_ATTN_VEC=1`. Other setups stay on the scalar kernel unless they set the flag.

## Measured A/B (dual RTX 3090)

Windows 11, CUDA 13.3, sm_86, Qwen4-35B-A3B UD-Q6_K, 1M context, int8 K/V, MTP `--spec 4`.

Greedy output with the flag on was byte-identical to flag-off on the 128-token fingerprint, the ~10.7K reply and decode, and the ~63K decode. No crashes.

| Case | Flag off | `FNX_ATTN_VEC=1` |
|---|---:|---:|
| Decode at ~10.7K context | ~308 tok/s | **~315 tok/s** (+2–3%) |
| Decode at ~63K context | ~231 tok/s | **~239 tok/s** (+3–4%) |
| Short-prompt decode | ~332 tok/s | ~332 tok/s (unchanged) |
| Short TTFT | ~51 ms | ~51 ms (unchanged) |
| ~10.7K prefill | ~1.86 s | ~1.86 s (unchanged) |
| Free VRAM after load | ~282 / 915 MiB per card | ~282 / 915 MiB per card (unchanged) |

## What it changes

Decode attention (`k_attn_part` in `engine/src/split/src/kernels.cu`) walks this card's QSA-selected positions (`QSA_TOP_K=2048`, 16 splits, chunks of 32). On the int8 K/V path each of the 256 threads currently loads one int8 K, one int8 V, and the matching f16 scales, one position at a time.

`FNX_ATTN_VEC=1` launches `k_attn_part_vec` instead, only when the cache is int8 (`g.q8`). f16 K/V (`FNX_KV8=0`) stays on `k_attn_part`.

The new kernel:

1. Collects the chunk's 32 local positions once into shared memory.
2. Copies each K row of the KV head as sixteen 16-byte pieces (`cp.async.cg` 16 B on NVIDIA sm_80+, `uint4` otherwise) and each position's eight f16 scales as one 16-byte copy. That is one scale load per position per head, not one per thread.
3. Dequantizes with the same product as the scalar kernel: `(float) int8 * __half2float(scale)`, written to the same `kk[position][dim]` layout.
4. Runs the original Q·K loop: `sacc = fmaf(q[hh][d], kk[lane][d], sacc)` for `d = 0 .. HD-1`, then the same online-softmax (`wmax`, `__expf`, `wsum`).
5. After the scores, copies V the same way, dequantizes into `vr[pp]`, then the same `acc *= scale` and `acc = fmaf(e[hh][pp], vr[pp], acc)` order.

K and V share the `kk` shared-memory slab (V is copied after the scores finish with K), so the block stays under the 48 KB static shared-memory limit on Flash-Next (`ATT_MAXH=12`) as well as Qwen4 (`ATT_MAXH=8`).

Host launch sites: `attn()` and `attn_part_lanes()`.

## Expected effect

Long-context decode is the case that hits this kernel every token: after QSA is active (more than 512 blocks, about 2K tokens), each decode step gathers up to 2048 selected positions, split across the two cards. The scalar path issues a 1-byte K load, a 1-byte V load, and repeated scale loads per thread per position. The vector path issues 16-byte copies of each gathered row. The measured gain is the table above. Short-prompt decode, short TTFT, prefill and free VRAM did not move. Prefill attention is a different kernel and is unchanged.

## Bit-exact argument

The rewrite changes how bytes move, not the arithmetic:

- Same int8 codes and same f16 scales, same dequant product `int8 * __half2float(scale)` (int8 promotes to float, then multiplies).
- Same stored `kk[lane][d]` values, so the Q·K fmaf chain is the same operands in the same `d` order.
- Same softmax: `rsqrtf(HD)`, warp `wmax` / `wsum`, `__expf`, and the `scale[hh]` rescale of `acc`.
- Same V dequant and the same `pp` then `hh` fmaf order into `acc`.
- Tail positions of a partial chunk still contribute `kk=0`, `vr=0`, and score `-INFINITY`.
- Split count, chunk size, QSA list, and the later `k_attn_local` / merge kernels are unchanged.

`--use_fast_math` is already on for both kernels. The score and accumulate loops are the same source as `k_attn_part`, reading the same `kk` / `vr` values, so the compiler sees the same fmaf chain.

A/B on the cards: greedy decode, byte-equal `content` and `reasoning_content`. Any mismatch means leave the flag off and report it.

## PowerShell A/B (Windows 11, dual RTX 3090)

Rebuild `strata-split-2.exe` after pulling this change (`contrib\reb-dual3090\build_split.bat`). Stop any server on port 8090 first. Keep the rest of the 1M config as it is (`FNX_PF_ROWS=2048`, int8 K/V, GPU vision). Do not set `FNX_KV8=0`.

The shipped 1M JSON sets `FNX_ATTN_VEC=1`, and the server copies config `env` over the process environment. For run A, set `"FNX_ATTN_VEC": "0"` in `runs\dual-q6-1m-vision.json`. For run B, set it back to `"1"`. Compare the two JSON replies and the engine-log decode tok/s lines.

```powershell
$root = if ($env:STRATA_ROOT) { $env:STRATA_ROOT } else { 'C:\strata' }
$model = 'qwen4-35b-a3b-q6kxl-dual3090-1m'
$log = "$root\runs\dual-q6-1m.log"
$shortPrompt = 'List the first 12 Fibonacci numbers, comma separated.'
# Same long text both runs. ~800 repeats is well past QSA (512 blocks, about 2048 tokens).
$longPrompt = (('The dual RTX 3090 decode path walks QSA-selected KV positions. ' * 800) + "`n`nReply with the single word PONG and nothing else.")

function Stop-IfUp {
    powershell -NoProfile -ExecutionPolicy Bypass -File "$root\launch\Stop-StrataDual.ps1"
}
function Start-Run([bool]$vec) {
    $cfgPath = "$root\runs\dual-q6-1m-vision.json"
    $cfg = Get-Content $cfgPath -Raw | ConvertFrom-Json
    $cfg.env.FNX_ATTN_VEC = $(if ($vec) { '1' } else { '0' })
    $cfg | ConvertTo-Json -Depth 8 | Set-Content -Path $cfgPath -Encoding UTF8
    powershell -NoProfile -ExecutionPolicy Bypass -File "$root\launch\Start-StrataDual-1M.ps1"
}
function Invoke-Greedy([string]$prompt, [int]$maxTokens) {
    $body = @{
        model = $model
        messages = @(@{ role = 'user'; content = $prompt })
        max_tokens = $maxTokens
        temperature = 0
    } | ConvertTo-Json -Depth 5 -Compress
    Invoke-RestMethod http://127.0.0.1:8090/v1/chat/completions -Method Post -ContentType 'application/json; charset=utf-8' -Body $body
}
function Get-DecodeTokS {
    (Select-String -Path $log -Pattern 'generated .* tok/s' | Select-Object -Last 1).Line
}
function Field($resp, [string]$name) { [string]$resp.choices[0].message.$name }

# ----- A: FNX_ATTN_VEC=0 (scalar k_attn_part) -----
Stop-IfUp
Start-Run $false
$aShort = Invoke-Greedy $shortPrompt 100
$aLong = Invoke-Greedy $longPrompt 64
$aTok = Get-DecodeTokS

# ----- B: FNX_ATTN_VEC=1 -----
Stop-IfUp
Start-Run $true
$bShort = Invoke-Greedy $shortPrompt 100
$bLong = Invoke-Greedy $longPrompt 64
$bTok = Get-DecodeTokS

'Same short content: {0}' -f ((Field $aShort 'content') -ceq (Field $bShort 'content'))
'Same short reasoning_content: {0}' -f ((Field $aShort 'reasoning_content') -ceq (Field $bShort 'reasoning_content'))
'Same long content: {0}' -f ((Field $aLong 'content') -ceq (Field $bLong 'content'))
'Same long reasoning_content: {0}' -f ((Field $aLong 'reasoning_content') -ceq (Field $bLong 'reasoning_content'))
'A long decode log: {0}' -f $aTok
'B long decode log: {0}' -f $bTok
```

Record the long-prompt `tok/s` from the log for A and for B. The short Fibonacci prompt is the existing smoke check (`0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89`); it is not the long-context measurement. After the A/B, copy `contrib\reb-dual3090\dual-q6-1m-vision.json` back over `runs\dual-q6-1m-vision.json` so the shipped default (`FNX_ATTN_VEC=1`) is restored.

The 1M configs ship with `"FNX_ATTN_VEC": "1"`. The engine default stays off when the variable is unset.

## Risks

- 16-byte copies need 16-byte-aligned K/V rows and scale rows. The page layout and the allocator (256-byte alignment) match the existing prefill 16-byte K/V loads; a future layout change that broke that alignment would fault only with the flag on.
- `k_attn_part_vec` holds extra registers (`ktmp`, `ksc`) around the copy. Spills would show up as slower decode, not as a wrong answer.
- Occupancy stays in the same shared-memory class as `k_attn_part` (still under 48 KB). It is not a tensor-core rewrite.
- HIP / pre-sm_80 builds take the `uint4` copy path, not `cp.async`. The dual 3090 build is sm_86 CUDA.
- CUDA graphs: set the flag before the process starts. Changing it on a live server does nothing until restart.
