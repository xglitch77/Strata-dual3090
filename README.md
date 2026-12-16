<div align="center">

# ⚡ Strata · Dual RTX 3090 Edition

### Qwen4-35B-A3B **UD-Q6_K_XL** with a **1,048,576-token context** on two 24 GB GeForce cards

![Context](https://img.shields.io/badge/context-1%2C048%2C576_tokens-blueviolet?style=for-the-badge)
![Decode @1M](https://img.shields.io/badge/decode%20%401M-157.5_tok%2Fs-brightgreen?style=for-the-badge)
![Decode @8K](https://img.shields.io/badge/decode%20%408K-246_tok%2Fs-brightgreen?style=for-the-badge)
![Switch](https://img.shields.io/badge/450K_conversation_switch-1.96_s-orange?style=for-the-badge)
![GPUs](https://img.shields.io/badge/GPUs-2%C3%97_RTX_3090_(sm__86)-76B900?style=for-the-badge&logo=nvidia)
![OS](https://img.shields.io/badge/Windows_11-CUDA_13.3-0078D6?style=for-the-badge&logo=windows)
![License](https://img.shields.io/badge/license-MIT-lightgrey?style=for-the-badge)

**A full million-token context, MTP speculative decoding and image input, on two 2020-era consumer GPUs with no NVLink.**

</div>

---

## 🏁 What to expect on identical hardware

Measured on Dec 16, 2026 with batch 1 and greedy decoding (temperature 0), with MTP K=4 drafts plus lookup drafts.
Each run asked for a 600-token answer after a long prompt. Full method: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

| Context in the prompt | Decode, stock QSA kernels | **Decode, this build** | Gain | Prompt read (prefill), this build |
|---:|---:|---:|---:|---:|
| ~8K | 246.3 tok/s | **246.4 tok/s** | 0% | 1.67 s |
| ~32K | 230.9 tok/s | **234.6 tok/s** | +2% | 5.5 s |
| ~64K | 227.3 tok/s | **234.8 tok/s** | +3% | 10.8 s |
| ~100K | 218.3 tok/s | **225.5 tok/s** | +3% | 17.3 s |
| ~256K | 182.5 tok/s | **209.0 tok/s** | +15% | 49 s |
| ~512K | 145.6 tok/s | **183.6 tok/s** | **+26%** | 114 s (was 126 s) |
| **~1.046M** | 93.8 tok/s | **157.5 tok/s** | **+68%** | **298 s** (was 368 s) |

| Also measured | Result |
|---|---|
| Short prompt (35 tokens) decode | **~420–430 tok/s** (428.5 and 422.7 tok/s) |
| Return to a 449,846-token conversation after a different one | **1.96 s** (449,824 tokens reused) instead of ~100 s |
| Needle-in-a-haystack at 256K / 512K / 768K / 1.046M, depths 10/50/90% | **12 of 12 found** |
| Output vs. the stock QSA kernels and vs. the earlier 1M build | **Identical** (greedy, short prompt and ~100K prompt) |
| K/V pool | **1,048,896 positions** (int8), **520 / 484 MiB VRAM free** after load |
| Peak temps (long prefills) | GPU0 core 83 °C, hotspot 96 °C, **memory junction 108 °C**; GPU1 62 / 76 / 92 °C |

### 🖥️ The test machine

| Part | Spec |
|---|---|
| System | Alienware Aurora R12 (board 0P0JWX, BIOS 1.1.30) |
| CPU | Intel Core i9-11900KF, 8 cores / 16 threads |
| RAM | 64 GB DDR4 (4 × 16 GB) at 3400 MT/s |
| GPUs | 2 × NVIDIA GeForce RTX 3090 24 GB (vBIOS 94.02.59.00.d6), **PCIe 4.0 x8 each**, no NVLink, 350 W limit (stock) |
| Driver / CUDA | NVIDIA 617.24, CUDA toolkit 13.3 (V13.3.73) |
| OS | Windows 11 Home 26H2 (build 26300.10253) |
| Model storage | Samsung 990 PRO 2 TB NVMe |
| Build tools | Visual Studio Build Tools 2022 17.14 (MSVC 14.44.35207), CMake 4.4.4, Ninja 1.13.2, Python 3.13.15 |

Machine-readable copy: [specs.json](specs.json).

> **Same hardware, different numbers?** Check the GPU memory clock under load first. The cards ran in P0 with the
> NVIDIA profile setting "CUDA – Force P2 State" turned **off**. In P2 the memory clock drops and decode was about 15% slower in earlier tests.
> <!-- TODO(owner): confirm the under-load memory clock and any AWCC/Afterburner clock offsets in use on Dec 16 -->

---

## 🚀 Quick start

```powershell
git clone https://github.com/xglitch77/Strata-dual3090.git C:\strata\src
```

Then follow **[docs/BUILD_AND_RUN.md](docs/BUILD_AND_RUN.md)**. It covers prerequisites, the model download, building, the run config and starting the server.
If you want a coding agent to do the install, point it at **[AGENTS.md](AGENTS.md)**.

Once it's running, Strata gives you an OpenAI-compatible API at `http://127.0.0.1:8090/v1` with the model id
`qwen4-35b-a3b-q6kxl-dual3090-1m`, plus a browser chat page at `http://127.0.0.1:8090/`.

---

## 🧠 Why this beats stock Strata on 2 × 3090

Two 24 GB cards are a tight fit for a 35B MoE at Q6 with a long context. Every MiB of VRAM that the K/V cache doesn't get costs
context, and every latency-bound kernel costs decode speed once the context gets long. This build makes these changes:

### 1. The model split across both cards, every layer
- The `strata-split-2` ("sFNX") engine is ported to the Qwen4-35B-A3B shapes (`-DSTRATA_SPLIT_Q4=ON`). Every layer runs on **both** cards:
  the attention and recurrent heads, each expert's FFN (512 → 256 per card), and the vocabulary. The K/V cache is split by position.
- GeForce cards have no P2P or NVLink, so the two per-layer sums are exchanged through page-locked host memory **in fp16**.
  `FNX_RING_F32=1` switches to fp32, which is slightly more accurate but about 30% slower decode.
- **Native Q6_K routed experts** (decode and tensor-core prefill tiles). Unsloth's merged tensors (`attn_qkv_gate`, `ssm_beta_alpha`,
  `hc_*_down_inject`) are read as zero-copy row views, so the published GGUF is used **as-is** with no repacking.
- Every routed expert stays in VRAM (`FNX_ARENA=0`, `FNX_EXPERT_RAM_GIB=off`), so no expert ever streams from RAM.

### 2. Vision encoder and mmproj on the CPU and system RAM
- Images go through `strata-vision`, Strata's own CPU Qwen vision tower (no ggml), with Unsloth's `mmproj-F16.gguf` held in **system RAM**.
- That uses **0 MiB of VRAM**, so the ~0.9 GB the projector would take on a card goes to the K/V cache.
- 16 encoder threads; images use 1,024 to 4,096 image tokens (`min_tokens` / `max_tokens` in the config).
- `file:///C:/...` image URLs, including %-escapes, resolve to local Windows paths. `data:` and `http(s)` URLs work too.

### 3. The exact int8 K/V pool, which is what makes 1M fit
Stock Strata sizes the **int8** K/V pool as if it were **f16**: it fits as many pages as the f16 bytes would hold, which is about **1.79×** more
positions than the context needs. Those extra pages only help when several requests run at once, and at `--batch 1` they sit unused.
At 512K the stock pool was really holding about 940K positions.

This build gives int8 rows **exactly** the context's pages, so `--max-context` sets the pool size:

> **1,048,896 positions** for 1,048,576 context, costing only **~420–460 MiB more per card** than the old 512K setup.

### 4. Faster QSA position-selection kernels, with identical picks
Qwen4 attends to a selected subset of past positions (QSA). At long context the selection kernels were most of the decode slowdown
(a decode round went from 9.6 ms at 100K to 23.8 ms at 1M).
- **Score:** each pooled key is read **once per window** instead of once for every query row.
- **Select:** uses 16-byte loads and warp-coalesced final passes, so it isn't latency-bound on a handful of SMs.
- The picks are **the same**. `qsa_select_test` compares the new kernels against the old ones on random, tied, sparse and misaligned inputs up to
  1,048,574 positions ("all equal"), and the greedy output is byte-identical.
- At 1M the score kernel takes 0.152 ms instead of 0.715 ms, and select 0.351 ms instead of 0.842 ms. A 1M decode round drops from 23.8 to 14.2 ms.
- `FNX_QSA_V1=1` switches back to the old kernels.

### 5. Conversation cache that survives agent workloads
- **12 conversation checkpoints, thinned evenly** (stock keeps the newest 6). A prompt that changes deep inside a long agent turn still reuses most of the cache.
- The cache **frees room before it parks** a new state, so host RAM no longer briefly holds the old states plus the new one.
- `--conversation-cache-mib 16384`: you can leave one 450K conversation for another and come back in **~2 s**.

### 6. MTP speculative decoding plus lookup
- Qwen's own MTP layer drafts **K=4** tokens a round, converted into the split engine's format (Q4_0 experts plus the draft layer's QSA indexer)
  by `contrib/reb-dual3090/mtp_rt_sfnx.py`. It uses a 40,525-token draft vocabulary.
- Lookup (n-gram) drafts help on repetitive text. The output is the same as plain decoding; it's just faster.

### 7. Server fixes
- A code fence glued to `</think>` ends the thinking block, which fixes empty answers. *(Niko1221, cherry-picked from upstream.)*
- A prefix the chat template won't render on its own no longer refuses the request. *(Niko1221, cherry-picked from upstream.)*
- The chat template maps OpenAI-style `reasoning_effort` values onto the model's own levels: medium→high, minimal→low, none→off.
- Qwen4 long-context thinking-block loop detection and `"wrap"` mode are included, ported from upstream PRs #8215, #9411, and #9103. The 1M config sets `"reasoning_loop_recovery": "wrap"` (the other dual Qwen4 templates in `contrib/reb-dual3090/` do too). A detected loop is closed with a short wrap-up on the same KV prefix, and the answer continues from there. Thinking that does not repeat is not cut.

---

## 🔧 Knobs (environment variables in the run config)

| Variable | Value here | What it does |
|---|---|---|
| `FNX_PF_ROWS` | `2048` | Rows per prefill chunk. **Do not raise it to 4096 with the 1M pool**: with `FNX_PF_QSA_ROWS=128` that matched output exactly and was 4% faster, but it left **0 MiB free** on both cards. |
| `FNX_PF_QSA_ROWS` | unset | Size of the QSA prefill score buffer (a multiple of 16). Only useful together with the above. |
| `FNX_QSA_V1` | unset | `1` = the old (stock) QSA decode kernels. |
| `FNX_RING_F32` | unset (0) | `1` = fp32 sums between the cards (lower KL, ~30% slower decode). |
| `FNX_KV8` | unset (1) | `0` = f16 K/V instead of int8 (the 1M context won't fit). |
| `FNX_MTP_EXPERTS` | `q4_0` | Format of the draft layer's experts (`experts-q4_0.bin`). |
| `FNX_ARENA` / `FNX_EXPERT_RAM_GIB` | `0` / `off` | Keeps every expert in VRAM with no expert RAM cache. |

---

## 🙏 Credits

- **Dual-3090 build engineered by Grok Bot (xAI) for [xglitch77](https://github.com/xglitch77).** Grok Bot did the engineering in this fork:
  the Qwen4 port of the two-card split engine, CPU vision on the split engine, the exact int8 K/V pool and 1M context, the faster QSA kernels,
  the conversation-cache changes, the MTP converter, the launch scripts, the benchmarks and these docs.
- **[Niko1221](https://github.com/Niko1221) and the Strata contributors** wrote [Strata](https://github.com/Niko1221/Strata), the engine,
  server and tools this is built on, plus the two server fixes cherry-picked here.
- **[alesha-pro](https://github.com/alesha-pro) (Alexey Fateev)** wrote [`qwen4-opt`](https://github.com/alesha-pro/Strata/tree/qwen4-opt),
  the sm_86 Qwen4-35B-A3B optimizations for a single RTX 3090 this fork includes. It also includes **Saatvik Viniak's** Qwen4 engine and packer work from that branch.
- **Unsloth** for the Qwen4-35B-A3B GGUFs, MTP GGUF and mmproj. **Qwen** for the model.

## 📜 License

MIT, the same as upstream. See [LICENSE](LICENSE): *Copyright (c) 2026 Niko1221 and the Strata contributors.* The changes in this fork are released under the same license.
