# FNX_ATTN_TC: tensor-core decode / MTP-verify attention (opt-in moonshot)

Opt-in. Default **off**. Unset or `FNX_ATTN_TC=0` keeps the CUDA-core split-K kernel `k_attn_part` and the same bits as before.

This is a performance experiment for 2× RTX 3090 (GA102, sm_86). The live 1M path uses int8 K/V, QSA (up to 2048 selected positions), and MTP verify windows of several rows. Prefill attention already runs on tensor cores (`k_pf_attn`). Decode did not.

No GPU was available on the machine that wrote this kernel. There are **no speed claims** here. Compile for sm_86 succeeded (CUDA 13.3, `nvcc` V13.3.73): `kernels.cu` with `FNX_KPART=5`, `-arch=sm_86`, Qwen4 geometry. PTX for `k_attn_part_tc` contains `wmma.mma` / `wmma.load` (ptxas lowers these to `mma.sync.m16n8k16` and `ldmatrix` on sm_86) and `cp.async`.

## What changed

`k_attn_part_tc` in `engine/src/split/src/attn_decode_tc.cuh`:

- Same launch grid as `k_attn_part`: `(ATT_SPLITS=16, T, NKVH)`, one block per (split, window row, KV head).
- Same outputs: per-split `acc[HD]` and `AttPart{m,z}`. `k_attn_local` and the card merge are unchanged.
- Same split-K range: context over 16 splits, rounded up to 32-position tiles.
- Tensor cores: QKᵀ and PV as f16×f16 with f32 accumulate, matching `k_pf_attn`. Q and P are rounded to f16.
- Gather: `cp.async` of the QSA-selected (or dense owned) K/V rows into shared memory. Int8 rows are dequantized to f16 with the per-32-value scale before the MMA.
- Online softmax over 32-position tiles, 16-lane row reduce.

MMA rows are the KV head's query heads (`ATT_QPK`), padded to 16. On Qwen4-35B-A3B that is 8 query heads per KV head. Verify rows are **not** packed into M: each row has its own QSA cell list, so T rows cannot share a K/V tile.

## Flag

| Var | Default | Values | Effect |
|---|---|---|---|
| `FNX_ATTN_TC` | unset (=0) | `0`, `1`, `2` | `0` CUDA-core decode attention. `1` tensor-core `k_attn_part_tc`. `2` run both on eager launches and log max abs diff of the split partials. |
| `FNX_ATTN_TC_CMP_N` | `32` | ≥0 | Compare-mode steps to log (`FNX_ATTN_TC=2`). |
| `FNX_CAPTURE_AFTER` | `0` on NVIDIA | ≥2 | Compare logs need eager windows. Set a large value so the first decode windows are not captured into a CUDA graph. |

HIP and builds with `FNX_ARCH < 80` ignore `1` and `2` and keep `k_attn_part`.

## Shapes that take the new path

When `FNX_ATTN_TC=1` or `2`, on NVIDIA sm_80+:

- Every decode / verify / batched-lane window with `1 ≤ T ≤ ATT_ROWS` (64), including **T=1**.
- Both int8 K/V (`FNX_KV8` default) and f16 K/V.
- QSA-selected lists and dense (`n_cells[t] < 0`) attention.
- Single-sequence `attn()` and multi-lane `attn_part_lanes()`.

T=1 still uses the MMA tile: M is the 8 query heads, not T. Whether that beats the CUDA-core kernel at T=1 is an A/B question for the live box. If it loses, leave the flag off for greedy T=1 decode and turn it on for MTP verify (`--spec 4` makes T up to 5 on a hit).

The prompt path (`attn_prompt` / `k_pf_attn` / `k_pf_attn_i8`) is unchanged.

Fallback to `k_attn_part`: flag off, HIP, arch < 80.

## Expected effect (unmeasured)

Decode attention at long context is mostly gathering scattered K/V and doing Q·K / P·V over ≤2048 QSA positions, split 16 ways. Tensor cores cut the arithmetic. `cp.async` hides some gather latency. Occupancy: 256 threads, ~51 KB dynamic shared memory (sm_86 opt-in). Grid at T=1 is 16×1×2 = 32 blocks on 82 SMs; MTP T=5 is 160 blocks.

A win is most plausible on MTP verify at 128K–512K, where each step attends a long selected list and T>1 fills more SMs. T=1 may be flat or slower: half the MMA rows are padding, and gather still dominates.

## Divergence risk

The new kernel is **not** bit-identical to `k_attn_part`:

- Q and softmax P are f16 (the CUDA-core kernel keeps f32).
- Head-dimension reduction is an MMA tree, not a 256-wide fmaf loop.
- Softmax tile is 32 positions with a 16-lane reduce, not a full-warp reduce.

Low-bit differences in attention output are expected. Greedy tokens can change if a logit tie or a near-tie flips. Treat `FNX_ATTN_TC=1` as a moonshot until compare mode and a quality spot-check look acceptable.

`FNX_ATTN_TC=2` runs the tensor-core kernel, copies its partials aside, runs `k_attn_part`, and prints

```text
fnx: FNX_ATTN_TC compare step N T=… max|dAcc|=… max|dM|=… max|dZ|=…
```

`dAcc` is the un-normalized split accumulator (before `k_attn_local`). CUDA graphs cannot `cudaMalloc` or copy to host, so compare is skipped while the stream is capturing. Use eager windows (below).

## PowerShell A/B (live dual-3090 box)

Stop the server first. Rebuild `strata-split-2.exe` after this change. Do not change GPU clocks or power limits.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File C:\strata\launch\Stop-StrataDual.ps1
```

### Compare mode (eager windows)

```powershell
$env:CUDA_VISIBLE_DEVICES = '0,1'
$env:FNX_ATTN_TC = '2'
$env:FNX_ATTN_TC_CMP_N = '32'
$env:FNX_CAPTURE_AFTER = '100000'
# start the same way as Start-StrataDual-1M.ps1, with those env vars visible to the engine process
powershell -NoProfile -ExecutionPolicy Bypass -File C:\strata\launch\Start-StrataDual-1M.ps1
Select-String -Path C:\strata\runs\dual-q6-1m.log -Pattern 'FNX_ATTN_TC'
# engine stderr may also land in dual-1m-server.err
Select-String -Path C:\strata\runs\dual-1m-server.err -Pattern 'FNX_ATTN_TC'
```

Send a short greedy prompt, then a long-context prompt. Record `max|dAcc|`, `max|dM|`, `max|dZ|`. diffs ≫ 1e-2 on `dAcc` after a few tiles are a kernel bug; diffs around 1e-3–1e-2 are the expected f16 / MMA drift.

### Decode tok/s

Measure stock (`FNX_ATTN_TC` unset) and `FNX_ATTN_TC=1` on the same exe. Keep `FNX_PF_ROWS=2048`. Short prompt, then ~128K, then ~512K context. Use temperature 0.

```powershell
$env:FNX_ATTN_TC = '1'
# restart the server, then:
$b = '{"model":"qwen4-35b-a3b-q6kxl-dual3090-1m","messages":[{"role":"user","content":"List the first 12 Fibonacci numbers, comma separated."}],"max_tokens":100,"temperature":0}'
(Invoke-RestMethod http://127.0.0.1:8090/v1/chat/completions -Method Post -ContentType 'application/json' -Body $b).choices[0].message.content
Select-String -Path C:\strata\runs\dual-q6-1m.log -Pattern 'tok/s' | Select-Object -Last 1
```

For 128K / 512K, prefill a long prompt (or reuse a cached conversation) and measure decode tok/s on a short continuation. Repeat with MTP on (`--spec 4` in the run config) so verify windows have T>1.

### Greedy compare

Same seed prompt, temperature 0, max_tokens 128, flag off vs `FNX_ATTN_TC=1`. Record whether the token strings match. A mismatch is allowed for this moonshot; count how often it happens.

### Quality spot-check prompts

Temperature 0, flag off vs on:

1. `List the first 12 Fibonacci numbers, comma separated.`
2. `Write a Python function that returns the nth Fibonacci number. No explanation.`
3. `Summarize the plot of a story that begins: the lighthouse keeper found a letter in a bottle.`
4. A 128K-context needle: hide a unique 8-digit code near the start of a long filler, then ask for the code.

If (1) fails or (4) misses the needle with the flag on, leave the flag off.

## Files

- `engine/src/split/src/attn_decode_tc.cuh` — kernel, `cp.async` gather, compare reduce
- `engine/src/split/src/kernels.cu` — `FNX_ATTN_TC` dispatch in `attn` / `attn_part_lanes`
