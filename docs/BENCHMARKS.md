# Benchmarks

All numbers were measured on the reference machine (see [specs.json](../specs.json)): 2 × RTX 3090 24 GB (+250 MHz VRAM overclock) on PCIe 4.0 x8 each, i9-11900KF,
64 GB DDR4-3400, Windows 11 26H2, driver 617.24, CUDA 13.3. Every number here was copied from a log. The source is named under each table.

The recommended live setup (from Dec 29, 2026) is Unsloth Dynamic v3.5 **UD-Q6_K** with a Q8_0 token embedding, `--batch 2`, and GPU vision.
From Dec 31, 2026 the engine also takes a short-prompt fast path (`FNX_SHORT_PF_MAX`, default 128) and skips the last-turn checkpoint on prompts shorter than `FNX_CKPT_MIN` (default 256). Section 0a is that latency measurement.
Sections 1–5 below are the earlier **UD-Q6_K_XL**, `--batch 1`, CPU-vision runs from Dec 15–16, 2026. They are kept as measured.

## 0a. Dec 31, 2026: short-prompt latency (UD-Q6_K, batch 2, GPU vision)

2 × RTX 3090, +250 MHz memory, 1M context, int8 K/V, MTP K=4, `--batch 2`, GPU vision. Ten streaming requests, temperature 0, short prompts such as `Say hi.`

Prompt segments of at most `FNX_SHORT_PF_MAX` tokens (default 128) go through the CUDA-graph `window()` + `draft()` path in 16-row chunks. `FNX_CKPT_MIN` (default 256) skips the last-turn checkpoint on shorter prompts. Set either variable to `0` to restore the previous path.

| Case | Metric | Before | After |
|---|---|---:|---:|
| Back-to-back (GPUs at P0) | time to first token | 120.1 ms (57.1–165.0) | **45.2 ms (40.8–57.3)** |
| Back-to-back | first answer token | 120.2 ms | **106.4 ms** |
| Back-to-back | total request | 174.0 ms | **120.1 ms** |
| Back-to-back | engine prompt read, 25–34 tokens | 106–154 ms | **34–50 ms** |
| Spaced 4 s apart (GPUs waking from P8) | time to first token | 412.1 ms | **299.0 ms** |
| Spaced 4 s | total request | 567.3 ms | **379.4 ms** |
| ~10,123-token prompt | read / decode | 1,818 ms / 307.7 tok/s | 1,743 ms / 307.2 tok/s (no regression) |

Greedy outputs were **4/4 bit-exact** (content and reasoning) against the previous build. GPU vision still works. VRAM is unchanged. After the production switch, short-prompt TTFT median was **43.6 ms**.
*Source: Dec 31, 2026 measurement on the reference machine (10 streaming requests, temperature 0).*

After about 4 s idle both 3090s drop to **P8** (210 MHz core / 405 MHz memory). That adds roughly **250 ms** to the next request. It is driver power-state behaviour and is unchanged by this path. Users who want the cards held in a higher P-state can set the NVIDIA "Prefer maximum performance" power setting, at the cost of idle power. That setting is not the default.

## 0b. Dual 3090 A/B: FNX_ATTN_VEC and STRATA_ADMIT_SHORT_FIRST

Windows 11, CUDA 13.3, sm_86, Qwen4-35B-A3B UD-Q6_K, 1M context, int8 K/V, MTP `--spec 4`. Greedy output with `FNX_ATTN_VEC=1` was byte-identical to the flag off on the 128-token fingerprint, the ~10.7K reply and decode, and the ~63K decode. No crashes.

| Case | Flag off | `FNX_ATTN_VEC=1` |
|---|---:|---:|
| Decode at ~10.7K context | ~308 tok/s | **~315 tok/s** (+2–3%) |
| Decode at ~63K context | ~231 tok/s | **~239 tok/s** (+3–4%) |
| Short-prompt decode | ~332 tok/s | ~332 tok/s |
| Short TTFT | ~51 ms | ~51 ms |
| ~10.7K prefill | ~1.86 s | ~1.86 s |
| Free VRAM after load | ~282 / 915 MiB | ~282 / 915 MiB |

The 1M configs now set `FNX_ATTN_VEC=1`. The engine default stays off. Method and the bit-exact argument: [experiments/FNX_ATTN_VEC.md](experiments/FNX_ATTN_VEC.md).

`STRATA_ADMIT_SHORT_FIRST=256` is set by `Start-StrataDual-1M.ps1`. With two 20K-token prefills queued, a short request's TTFT went from **6174 ms** to **704 ms**. A single long prefill was unchanged. No VRAM cost, identical output.

## 0c. Dual 3090 A/B: FNX_KV_HEADSPLIT

Windows 11, CUDA 13.3, sm_86, Qwen4-35B-A3B UD-Q6_K, 1M context, int8 K/V, MTP `--spec 4`, `--batch 2`, `FNX_ATTN_VEC=1`, `STRATA_ADMIT_SHORT_FIRST=256`. Run back to back: flag off, then on, then off again. Decode values are the median of 3. No crashes.

| Case | Flag off (two runs) | `FNX_KV_HEADSPLIT=1` |
|---|---:|---:|
| Short decode | 292.8 / 308.7 tok/s | **314.5 tok/s** |
| Decode at ~10.7K | 279.1 / 291.5 tok/s | **313.4 tok/s** |
| Decode at ~63K | 204.5 / 219.5 tok/s | **235.3 tok/s** |
| ~10.7K prefill | 2084 / 2000 ms | **1887 ms** |
| ~63K prefill | 11803 / 11383 ms | **10822 ms** |
| GPU0 VRAM | | about 2 MiB change |

That is about **+5% / +10% / +11%** decode and **7–8%** faster prefill. Greedy text is not bit-exact: it diverges within the first 12–150 characters because of the softmax reduction order. Answers stayed coherent on a coding prompt, a ~10.7K completion, ~63K long-context answers, and a vision description. Flag-off output stayed byte-identical to the previous build.

The 1M configs now set `FNX_KV_HEADSPLIT=1`. The engine default stays off. Method: [experiments/FNX_KV_HEADSPLIT.md](experiments/FNX_KV_HEADSPLIT.md).

## 0. Dec 29, 2026: UD-Q6_K vs UD-Q6_K_XL, batch 2, GPU vision

2 × RTX 3090, +250 MHz memory, 1M context, int8 K/V, MTP K=4, greedy, thinking off, 256 output tokens.

| Prompt | Model | Prefill tok/s | Decode tok/s | Draft accept |
|---|---|---:|---:|---:|
| ~1K | Q6_K_XL | 2,961 | 257.9 | 0.500 |
| ~1K | Q6_K v3.5 | 2,971 | 268.4 | 0.502 |
| ~64K | Q6_K_XL | 5,942 | 253.3 | 0.510 |
| ~64K | Q6_K v3.5 | 6,033 | 240.5 | 0.470 |
| ~256K | Q6_K_XL | 5,240 | 211.6 | 0.538 |
| ~256K | Q6_K v3.5 | 5,318 | 227.2 | 0.551 |

VRAM free at startup (engine log, before GPU vision is counted on the vision card): Q6_K_XL batch 2 **456 / 456 MiB**; Q6_K batch 2 **998 / 998 MiB**.
With GPU vision the engine line can read `VRAM free 0 / 998 MiB`. After the vision process is up, check nvidia-smi: each card needs at least 200 MB free.

Five coding tasks: both quants passed 5/5. Reasoning tokens in that short test were 12,673 (XL) vs 7,382 (Q6_K). Two later real agent runs did **not** reproduce a reasoning drop (per-call reasoning 2,369 vs 2,657).

Vision: a cat image took **2.5 s** end-to-end on the GPU vs **39.7 s** on the CPU. In real agent runs the median per image was **19.8 s** (CPU) → **6.5 s** (GPU).

### Tried and rejected (Dec 29, 2026)

| Knob | Result |
|---|---|
| `FNX_ONEHOP=2` | No per-round gain, and the output changed. |
| `--spec 6` / `--spec 8` | Identical output, no gain; code about 6% slower. |
| `FNX_PFX_ATTN_I8=1` | Prefill +6.5–8.1%, but greedy output diverged. |

## 1. QSA kernels: stock vs. this build (Dec 16, 2026, UD-Q6_K_XL, batch 1)

Same exe, same 1M config (`FNX_PF_ROWS=2048`). "Stock" is the same build run with `FNX_QSA_V1=1`, which switches back to the original kernels.

| Prompt size | Decode stock (tok/s) | **Decode new (tok/s)** | Gain | ms/round stock → new | Prefill stock | **Prefill new** | Prefill rate new |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8,000 | 246.3 | **246.4** | 0.0% | 9.37 → 9.37 | 1.66 s | **1.67 s** | ~4,800 tok/s |
| 32,000 | 230.9 | **234.6** | +1.6% | 9.32 → 9.17 | 5.52 s | **5.47 s** | ~5,860 tok/s |
| 64,000 | 227.3 | **234.8** | +3.3% | 9.77 → 9.47 | 10.95 s | **10.77 s** | ~5,940 tok/s |
| 100,000 | 218.3 | **225.5** | +3.3% | 9.92 → 9.61 | 17.65 s | **17.29 s** | ~5,780 tok/s |
| 256,000 | 182.5 | **209.0** | +14.5% | 12.27 → 10.71 | 51.5 s | **49.1 s** | ~5,220 tok/s |
| 512,000 | 145.6 | **183.6** | +26.1% | 14.96 → 11.87 | 126.2 s | **113.9 s** | ~4,500 tok/s |
| 1,046,000 | 93.8 | **157.5** | **+67.9%** | 23.78 → 14.16 | 368.4 s | **298.1 s** | ~3,510 tok/s |

*Source: `review\rev.out` ("sweep new" / "sweep v1" lines). Each prompt was sent twice. The table shows the first (cold) run.
The second (warm, prefill reused) run's decode is within 0.7% of it in every row. The prefill rate is the nominal size ÷ prefill time.*

**Method (`review\rev.py`):** before each size, the driver waited until both GPU memory junctions were under 95 °C. The prompt was a code-file haystack
of the given size followed by an essay question, and the answer was capped at 600 tokens (`max_tokens 600`). Decode tok/s is the engine's own
`generated / gen_ms` from its log line. A watchdog would have stopped the server if either memory junction went over 110 °C; it never fired.

### Kernel microbenchmarks at 1M (`qsa_select_test`)

| Kernel | Stock | New |
|---|---:|---:|
| score (T=5) | 0.715 ms (`k_idx_score`) | **0.152 ms** (`k_idx_score_rows`) |
| select (T=5) | 0.842 ms | **0.351 ms** |
| select (T=1) | 0.754 ms | **0.232 ms** |

Equality: random, ties, sparse and misaligned cases at p = 16,387, 100,003, 200,000, 1,048,559 and 1,048,574, on both cards: **all equal**. *Source: `review\rev.out`.*

### Output identity
| Comparison | Short prompt (35 tok) | ~100K prompt (99,372 tok) |
|---|---|---|
| New kernels vs. the earlier 1M build | identical (length 41) | identical (length 1,512) |
| Stock kernels (`FNX_QSA_V1=1`) vs. the earlier 1M build | identical | identical |

*Source: `review\rev.out` ("parity" lines).*

### Short-prompt decode
428.5 tok/s (new) and 422.7 tok/s (stock): 42 tokens generated, 31 of 33 drafts accepted, 11 rounds. *Source: `review\rev.out`.*

## 2. Conversation switch at 450K (Dec 16, 2026)

| Step | Prompt tokens | Reused | Wall |
|---|---:|---:|---:|
| Conversation A, first read | 449,814 | 0 | 100.58 s |
| Conversation B, first read | 449,814 | 0 | 99.09 s |
| **Back to A** (one more turn) | 449,846 | **449,824** | **1.96 s** |

*Source: `review\rev.out` ("switch" lines). `--conversation-cache-mib 16384`.*

## 3. 1M pool vs. the original 512K dual build (Dec 15, 2026, stock QSA kernels)

These runs used a different test script (`test-1m\t1m.py`: a needle or essay question after a code haystack, 600-token answers). Compare them with each other, not with section 1.

| Build | Prompt | Decode (tok/s) | Prefill |
|---|---:|---:|---:|
| Original 512K build (int8 pool sized as f16) | 255,828 | 179.2 | 46.9 s |
| Original 512K build | 519,736 | 136.6 | 120.5 s |
| 1M exact pool | 255,864 | 179.9 | 52.3 s |
| 1M exact pool | 511,751 | 151.4 | 127.1 s |
| 1M exact pool | 767,783 | 122.2 | 227.5 s |
| 1M exact pool | 1,045,464 | 92.7 | 370.3 s |

Needle retrieval with the 1M pool: depths 10/50/90% at 256K, 512K, 768K and 1.046M, **12/12 correct**. The original build: 256K and 520K at depth 50%, 2/2.
Conversation switch at 450K: original build 1.82 s, 1M pool 2.19 s.
*Source: `test-1m\results.jsonl`, `test-1m\run-orig.out`, `test-1m\run-1m.out`, `test-1m\sw-orig.out`.*

## 4. Prefill-rows experiment (not adopted)

`FNX_PF_ROWS=4096` plus `FNX_PF_QSA_ROWS=128` with the 1M pool: output identical to both the original 512K build and the 1M build, and 512K prefill took
109.2 s instead of 113.9 s (−4%). But the engine reported **`VRAM free 0 / 0 MiB`**, so it isn't used. *Source: `review\rev.out` ("pf4096" lines).*

## 5. Temperatures during the Dec 16 runs

| | Core | Hotspot | Memory junction |
|---|---:|---:|---:|
| GPU0 (top) | 83 °C | 95.9 °C | **108 °C** |
| GPU1 | 62 °C | 76.4 °C | 92 °C |

*Source: `review\rev.out` ("peaks"). Read with HWiNFO-style sensors.*

## What "stock" means here

- **Upstream Strata** (Niko1221/Strata at merge base `781d7d55a`) had no Qwen4-35B-A3B port of its two-card split engine. That port is commit
  `89ddad2c0` in this fork, so there's no upstream two-card number to compare against.
- **alesha-pro/qwen4-opt** (single RTX 3090) reports 288.8–319.6 tok/s decode with **UD-IQ4_XS** at up to 262,144 context. That's a smaller quant
  on one card; see its README. This fork runs **Q6_K** (and previously **Q6_K_XL**) at **4×** that context.
- The "stock QSA" columns in section 1 are this fork with the original selection kernels, and they're the fairest same-hardware baseline.
