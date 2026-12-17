# Benchmarks

All numbers were measured on the reference machine (see [specs.json](../specs.json)): 2 × RTX 3090 24 GB (+250 MHz VRAM overclock) on PCIe 4.0 x8 each, i9-11900KF,
64 GB DDR4-3400, Windows 11 26H2, driver 617.24, CUDA 13.3. Model: Qwen4-35B-A3B **UD-Q6_K_XL** (Unsloth), int8 K/V, MTP K=4 + lookup,
`--batch 1`, greedy (temperature 0). Every number here was copied from a log. The source is named under each table.

## 1. QSA kernels: stock vs. this build (Dec 16, 2026)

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
  on one card; see its README. This fork runs the larger **Q6_K_XL** at **4×** that context.
- The "stock QSA" columns in section 1 are this fork with the original selection kernels, and they're the fairest same-hardware baseline.
