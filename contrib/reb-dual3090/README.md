# reb-dual3090: Qwen4-35B-A3B UD-Q6_K, 1M / 512K context, all-cards tensor split on 2x RTX 3090 (Windows)

Engine: `strata-split-2` (the sFNX all-cards split engine) ported to Qwen4-35B-A3B shapes (`-DSTRATA_SPLIT_Q4=ON`), Windows/MSVC/CUDA 13.3, sm_86.

- Every layer on both cards: recurrent/attention heads, each expert's FF (512 -> 256 a card), and the vocab split; KV cache split by position.
- Two sums a layer exchanged through page-locked host memory (no P2P/NVLink on GeForce).
- Native Q6_K routed experts (decode gate|up/down, prefill vec + tensor-core MMA tile), K-quant column slices on whole blocks.
- Unsloth merged tensors (attn_qkv_gate, ssm_beta_alpha, hc_*_down_inject) read as zero-copy row views; BF16/F16 PLE tensors converted at load.
- Recommended weights: Unsloth Dynamic v3.5 **UD-Q6_K** (Hugging Face folder `UD-Q6_K/`). Shard 1 stores `token_embd.weight` as Q6_K; `strata-split-2` requires Q8_0, so run `conv_emb.py` first. The served model id stays `qwen4-35b-a3b-q6kxl-dual3090-1m` (and `...-512k`) so existing clients keep working.
- Previous / alternative weights: **UD-Q6_K_XL**. Those shards already have a Q8_0 embedding, so they load without `conv_emb.py`. They leave less VRAM, so pair them with CPU vision (`dual-q6-1m-vision-xl.json`).
- MTP drafter: `contrib/reb-dual3090/mtp_rt_sfnx.py` converts the Unsloth MTP GGUF to the split engine's draft-layer folder (q4_0 experts).

Files: launch scripts (Start/Stop-StrataDual.ps1), run configs, bench/quality scripts, build scripts, `conv_emb.py`, the edit scripts (patch5-8.py; patch1-4 are folded into the commit),
chat_template.jinja (maps reasoning_effort medium->high, minimal->low, none->off so OpenAI-style agent clients work).
Env for the run: FNX_MTP_EXPERTS=q4_0 FNX_ARENA=0 FNX_EXPERT_RAM_GIB=off FNX_PF_ROWS=2048 FNX_ATTN_VEC=1 FNX_KV_HEADSPLIT=1 (with the expert RAM cache off, FNX_EXPERT_PROFILE is not read). The engine defaults for `FNX_ATTN_VEC` and `FNX_KV_HEADSPLIT` stay off; the 1M JSON configs turn them on. `Start-StrataDual-1M.ps1` sets `STRATA_ADMIT_SHORT_FIRST=256` for the server.
Short-prompt defaults (engine, not required in the JSON): `FNX_SHORT_PF_MAX=128` (prompt segments of at most 128 tokens use the graph-captured window path; `0` disables), `FNX_CKPT_MIN=256` (skip the last-turn checkpoint when that boundary is below token 256; `0` restores the old behaviour). `FNX_PF_TIMING=1` logs the read breakdown.

## Embedding conversion (`conv_emb.py`)
- Reads Unsloth's UD-Q6_K shard 1, re-encodes only `token_embd.weight` from Q6_K to Q8_0, writes a compatibility copy, and hard-links shard 2 (copies it if the hard link fails).
- Originals are only read. Relative RMSE vs the dequantized Q6_K values is about 0.5%. Converted shard 1 is 29,310,148,704 B (+123,166,720 B).
- Example: `python conv_emb.py --shard1 models\unsloth\Qwen4-35B-A3B-GGUF\UD-Q6_K\Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf --out-dir models\qwen4-q6k-embq8`

## Vision (GPU default, CPU fallback)
- `build_vision_cuda.bat` builds the CUDA encoder (`STRATA_VISION_CUDA=ON`, arch 86) into `bld-vision-cuda\bin`. This is the default.
- `build_vision.bat` still builds the CPU encoder into `bld-vision\bin`.
- Default 1M config `dual-q6-1m-vision.json`: GPU vision on `cuda_device` 0. Put vision on the card that is **not** driving the display (`nvidia-smi` `display_active`); if that is GPU1, set `cuda_device` to 1.
- CPU fallback: `dual-q6-1m-vision-cpu.json`. Use it when a card has under 200 MB free after load, when you run UD-Q6_K_XL, or when the display card is the only one with headroom.
- GPU vision needs about 1.2–1.5 GB on one card (measured: 1,156 MiB warm at 4,096 image tokens, 1,484 MiB dedicated peak). With UD-Q6_K there is room on a desktop dual 3090.
- Speed: a cat image took 2.5 s end-to-end on the GPU vs 39.7 s on the CPU; real agent runs had a median of 6.5 s per image on the GPU vs 19.8 s on the CPU.
- `file:///C:/...` image URLs (and %-escapes) resolve to local Windows paths; data: and http(s) URLs work too.
- The split engine's GENI/M-RoPE path needed no Qwen4 port (embedding width 2048 = N, interleaved M-RoPE 11/11/10 matches, ple.image_token_id read from the GGUF).

## 1M context (exact int8 K/V pool) and data
- `dual-q6-1m-vision.json` + `Start-StrataDual-1M.ps1`: 1,048,576 context, `--batch 2`, `--conversation-cache-mib 16384`, `FNX_PF_ROWS=2048`, `FNX_ATTN_VEC=1`, `FNX_KV_HEADSPLIT=1`, `STRATA_ADMIT_SHORT_FIRST=256`, GPU vision.
- `--batch 2` keeps two slots (~64 MiB/card) so a second request can run without evicting the first conversation's cache. `--batch 1` is fine if you need that VRAM back.
- After the engine and vision process are both up, each card must show at least **200 MB free** in `nvidia-smi --query-gpu=index,memory.used,memory.total,memory.free --format=csv`. The engine's own `VRAM free` line can read 0 on the vision card; that is expected. nvidia-smi is the check.
- `data/draft_vocab.bin`: the 40,525-id MTP draft vocabulary the benchmarks used (copy it into the folder `mtp_rt_sfnx.py` writes).
- Paths default to `C:\strata`; set `STRATA_ROOT` for another folder (the JSON configs hold absolute paths: edit them to match).
- Launchers bind `127.0.0.1`. They print the vision mode from the config's `vision.gpu`.
