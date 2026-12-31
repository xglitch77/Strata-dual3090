# FNX_MOE_SM86: Q6_K expert decode on sm_86

Opt-in kernel for the dual RTX 3090 split engine. Default is off. The stock path is unchanged unless `FNX_MOE_SM86=1`.

This note records the design and a bytes-per-token estimate. There is no GPU on the machine that wrote the kernel, so it makes no speed claim.

## Which kernel, and why it is hot

Decode on Qwen4-35B-A3B is a matrix-vector product over the routed experts. Unsloth UD-Q6_K stores:

| Tensor | Type |
|---|---|
| `ffn_gate_exps` / `ffn_up_exps`, layers 0–15 | Q5_K |
| `ffn_gate_exps` / `ffn_up_exps`, layers 16–39 | Q6_K |
| `ffn_down_exps`, every layer | Q6_K |
| shared expert, attention, output | Q8_0 (the dense `q8s` kernels) |
| router | F32 |

So the Q6_K decode work is the expert down projection on all 40 layers, plus expert gate/up on layers 16–39. The stock launch is `k_moe_gu` / `k_moe_gu_sd` / `k_moe_down` in `engine/src/split/src/moe.cuh`, each calling `vec_dot_q6_K_q8_1` (`qdot.cuh`).

On two cards each expert slice is:

- gate/up: 512 rows × 2048 columns, 1680 bytes a row, 860160 bytes an expert
- down: 2048 rows × 256 columns, 210 bytes a row, 430080 bytes an expert

Top-8 routing, one token, one card, weights read once:

- down, 40 layers: 40 × 8 × 430080 = 137625600 bytes
- gate/up, 24 Q6_K layers: 24 × 8 × 860160 = 165150720 bytes
- total unique Q6_K expert bytes: **302776320 (288.75 MiB) per token per card**

At the 3090's 936 GB/s GDDR6X peak that is a 0.32 ms floor per card per token for these weights alone. The rig's +250 MHz memory clock raises the ceiling; this note keeps 936 GB/s as the named peak.

Q6_K blocks are 210 bytes, so a row is only 2-byte aligned. The stock dot loads `ql` and `qh` with `get_int_b2` (two `uint16` loads). A warp of 32 lanes covers one 256-value block, and every lane also reloads the block's `d` and its scales. With MTP the verify window is `T` rows (`--spec 4`, and `--batch 2` can fill more of the 16-row window). A job groups the window's tokens that hit the same expert, but the stock loop still calls the dot once per token, so those weight loads are issued again for every token of the job.

## Design (`FNX_MOE_SM86=1`)

Source: `engine/src/split/src/moe_q6k.cuh`, launched from `kernels.cu` (`FNX_KPART == 2`) only when the flag is 1 and the row layout is Q6_K (`ncols` a multiple of 256, `row_bytes = ncols/256*210`). Gate/up also requires `ncols == N` (2048), the shape the stock launcher already requires.

Two changes, both aimed at weight traffic:

1. **Stage the 210-byte block in shared memory, once per warp.** One warp owns one output row, 32 lanes, `iqs = lane`, the same mapping as the stock `G = 32` launch. The warp copies 105 `uint16` values (2-byte aligned, coalesced). Each lane then unpacks its slice in registers: `vl`, `vh`, the two scales, `d`. Gate/up uses 256-thread blocks (8 rows) and `__launch_bounds__(256, 3)` for the 82 SMs. The next k-block is copied into the other shared-memory slot while the current slot is dotted (software double buffer). `cp.async` is not used: a 16-byte async copy needs 16-byte alignment, and Q6_K blocks are only 2-byte aligned.

2. **Reuse that slice across the job's tokens.** After the unpack, the lane runs the same arithmetic as `vec_dot_q6_K_q8_1_impl_mmvq` for every token, in the same k-block order. The 32-lane xor reduction is `job_store<32>`, the same as the stock gate/up path. Down keeps the stock unit split (`DN_U = 32`, four `iqs` values a unit) and the same sum over units.

Shared memory is a few KB a block (gate/up: 8 × 2 × 224 bytes of weight tile). No persistent device buffer is added.

Not done, and why:

- L2 persistence (`cudaStreamSetAttribute` access-policy window) for the router or the shared expert. Those tensors are small next to the routed Q6_K bytes, and a window that is too wide evicts the expert rows this kernel is trying to keep. Left off.
- Warp specialization and tensor-core MMA for `T ≤ 16`. The prompt path already has Q6_K MMA (`moe_mma.cuh`). Decode stays on the integer dot so the accumulation order can stay the stock order.
- `FNX_MOE_SM86=2` is reserved for a future kernel that changes accumulation order. This build refuses any value other than 0 or 1.

## Bit-exactness

`FNX_MOE_SM86=1` keeps, for each output:

- the same `iqs` → (`ql`, `qh`, scale, `bq8_offset`) mapping as `vec_dot_q6_K_q8_1`
- the same `qd_vsubss4(..., 0x20202020)`, `qd_dp4a`, and `sumf += d8[i] * (dp4a * sc)` then `d * sumf`
- the same `tmp[j] +=` over k-blocks `0 .. ncols/256-1`
- the same 32-lane reduction on gate/up, and the same unit-order sum on down

The shared expert still rides in the gate/up launch (`shexp_down_blocks`), same as `k_moe_gu_sd`.

The device kernel was compiled for `sm_86` and was not run (no GPU on the build VM). Greedy byte compare on the dual-3090 machine is the acceptance test.

## Compile (this VM)

`nvcc` 12.0.140, `-arch=sm_86`, the same `-D` flags as the dual-3090 split build (`FNX_Q4=1`, `FNX_NCARD=2`). `kernels.cu` part 2 compiled to an object with exit code 0. The Windows tree is built with CUDA 13.3; this kernel uses no CUDA 13-only feature.

ptxas, no spill stores or loads on any of these entries:

| Kernel | Registers | Static smem |
|---|---:|---:|
| `k_moe_gu_q6k<T>` T=1..16 | 40–42 | 3728 B |
| `k_moe_gu_q6k_sd<1>` | 40 | 4016 B |
| `k_moe_gu_q6k_sd<16>` | 79 | 8336 B |
| `k_moe_down_q6k` | 40 | 11920 B, plus the launch's `T * 256 * 4` bytes of partial sums |
| `k_moe_gu_q6k_big` | 40 | 4112 B |
| `k_moe_down_q6k_big` | 65 | 28688 B |

40 registers and 256 threads leaves room for several blocks an SM. The shared-expert variant at T=16 uses 79 registers, still within three 256-thread blocks on the 64K register file.

## Bytes per token (estimate, not a measurement)

Assume top-8, no expert reuse across the 8 picks, weights counted once per expert per layer. "Issued" is the load traffic the stock source asks for, before cache coalescing and broadcast.

| Path | Weight bytes issued, T tokens of one job | Notes |
|---|---|---|
| Stock | about `T × 1.83 × unique` if the compiler does not hoist the loads out of the token loop | 32 lanes × (`ql` 4 + `qh` 4 + 2 scales + `d` 2) = 384 bytes issued per 210-byte block |
| `FNX_MOE_SM86=1` | `1 × unique` per job, then activations only | the 210-byte block is copied once |

Per token per card, unique Q6_K expert weights: 288.75 MiB.

| Window | Stock, if weight loads miss and repeat per token | New, weights once per job |
|---|---|---|
| T = 1 (short decode step) | unique, plus redundant `d`/scale/qh issues inside the warp | unique; fewer issued loads |
| T = 5 (MTP verify, spec 4) | up to about 5× unique if L2 does not hold the job's experts | unique bytes of the experts the job actually hits |

L2 on a 3090 is 6 MB. One layer's top-8 Q6_K gate/up plus down is about 8 × (0.82 + 0.41) = 9.8 MB, so a layer does not fit in L2. One expert does (about 1.2 MB). The stock grid runs many experts at once (`grid.y = njobs`), which is what pushes re-reads out of L2. The new kernel still reads each expert's bytes; it stops asking for them again on every token of the job.

Q5_K gate/up on layers 0–15, Q8_0 dense projections, attention, and the router are unchanged.

Roofline, unique bytes only, 936 GB/s, one card: 0.32 ms per token for the Q6_K expert weights. That is a floor, not a prediction of tok/s.

## Build and A/B on the dual-3090 machine

Rebuild the split engine the usual way (`contrib/reb-dual3090/build_split.bat`). The new file is included only in kernel part 2.

PowerShell, server already stopped:

```powershell
# A: stock
Remove-Item Env:FNX_MOE_SM86 -ErrorAction SilentlyContinue
powershell -NoProfile -ExecutionPolicy Bypass -File C:\strata\launch\Start-StrataDual-1M.ps1

$b = '{"model":"qwen4-35b-a3b-q6kxl-dual3090-1m","messages":[{"role":"user","content":"List the first 12 Fibonacci numbers, comma separated."}],"max_tokens":128,"temperature":0}'
(Invoke-RestMethod http://127.0.0.1:8090/v1/chat/completions -Method Post -ContentType 'application/json' -Body $b).choices[0].message.content
Select-String -Path C:\strata\runs\dual-q6-1m.log -Pattern 'tok/s' | Select-Object -Last 1

powershell -NoProfile -ExecutionPolicy Bypass -File C:\strata\launch\Stop-StrataDual.ps1
```

```powershell
# B: sm_86 Q6_K decode
$env:FNX_MOE_SM86 = '1'
powershell -NoProfile -ExecutionPolicy Bypass -File C:\strata\launch\Start-StrataDual-1M.ps1

$b = '{"model":"qwen4-35b-a3b-q6kxl-dual3090-1m","messages":[{"role":"user","content":"List the first 12 Fibonacci numbers, comma separated."}],"max_tokens":128,"temperature":0}'
(Invoke-RestMethod http://127.0.0.1:8090/v1/chat/completions -Method Post -ContentType 'application/json' -Body $b).choices[0].message.content
Select-String -Path C:\strata\runs\dual-q6-1m.log -Pattern 'tok/s' | Select-Object -Last 1
```

Greedy byte compare: save both `message.content` strings and require them to be identical. The Fibonacci reply must still contain `0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89` (or the same sequence starting at 1).

Long context, same A/B, greedy:

```powershell
# ~100K-token prompt: repeat a fixed paragraph until the tokenizer reports about 100000 tokens,
# then max_tokens 64, temperature 0. Record decode tok/s from the log for FNX_MOE_SM86 unset and for =1.
# Compare the 64 generated tokens byte for byte.
```

Keep the server on `127.0.0.1`. Do not change clocks, power limits, or fans for this test. After load, `nvidia-smi` free memory should stay at least 200 MB on each card; this kernel adds no persistent VRAM.

Unset the flag (or set `0`) to return to the stock kernels.
