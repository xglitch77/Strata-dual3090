# reb-dual3090: Qwen4-35B-A3B UD-Q6_K_XL, 512K context, all-cards tensor split on 2x RTX 3090 (Windows)

Engine: `strata-split-2` (the sFNX all-cards split engine) ported to Qwen4-35B-A3B shapes (`-DSTRATA_SPLIT_Q4=ON`), Windows/MSVC/CUDA 13.3, sm_86.

- Every layer on both cards: recurrent/attention heads, each expert's FF (512 -> 256 a card), and the vocab split; KV cache split by position.
- Two sums a layer exchanged through page-locked host memory (no P2P/NVLink on GeForce).
- Native Q6_K routed experts (decode gate|up/down, prefill vec + tensor-core MMA tile), K-quant column slices on whole blocks.
- Unsloth merged tensors (attn_qkv_gate, ssm_beta_alpha, hc_*_down_inject) read as zero-copy row views; BF16/F16 PLE tensors converted at load.
- MTP drafter: tools/mtp_rt_sfnx.py converts the Unsloth MTP GGUF to the split engine's draft-layer folder (q4_0 experts).

Files: launch scripts (Start/Stop-StrataDual.ps1), run configs, bench/quality scripts, build scripts, the edit scripts (patch5-8.py; patch1-4 are folded into the commit),
chat_template.jinja (maps reasoning_effort medium->high, minimal->low, none->off so OpenAI-style agent clients work).
Env for the run: FNX_MTP_EXPERTS=q4_0 FNX_ARENA=0 FNX_EXPERT_RAM_GIB=off (with the expert RAM cache off, FNX_EXPERT_PROFILE is not read).

## Vision (CPU, 0 VRAM)
- `build_vision.bat` builds `strata-vision` (Strata's own Qwen vision tower, no ggml) for this CPU into `bld-vision\bin`.
- `dual-q6-512k-vision.json` = the dual config + `--vision` on the engine + a `vision` block (exe, Unsloth `mmproj-F16.gguf`, model path).
  Images are capped at the CPU reader's default 300 image tokens (~3.3 s encode on an i9-11900KF; 1024 tokens = ~17-19 s).
- server.py: `file:///C:/...` image URLs (and %-escapes) now resolve to local Windows paths (patch9.py); data: and http(s) URLs worked already.
- The split engine's GENI/M-RoPE path needed no Qwen4 port (embedding width 2048 = N, interleaved M-RoPE 11/11/10 matches, ple.image_token_id read from the GGUF).
- Start-StrataDual.ps1 starts the vision config by default (text speed and VRAM unchanged).

## 1M context (exact int8 K/V pool) and data
- `dual-q6-1m-vision.json` + `Start-StrataDual-1M.ps1`: 1,048,576 context, `--conversation-cache-mib 16384`, `FNX_PF_ROWS=2048`.
- `data/draft_vocab.bin`: the 40,525-id MTP draft vocabulary the benchmarks used (copy it into the folder `mtp_rt_sfnx.py` writes).
- Paths default to `C:\strata`; set `STRATA_ROOT` for another folder (the JSON configs hold absolute paths: edit them to match).
