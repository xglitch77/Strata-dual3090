# AGENTS.md: deterministic install guide for coding agents

You are installing **Strata Dual RTX 3090 Edition** (Qwen4-35B-A3B UD-Q6_K, 1,048,576 context, 2 × RTX 3090, Windows 11).
Follow the steps in order. After each step, run its **VERIFY** check and compare against **EXPECT**. If a check fails, stop and report it to your user
rather than improvising. Human-readable version: [docs/BUILD_AND_RUN.md](docs/BUILD_AND_RUN.md).

The served model id stays `qwen4-35b-a3b-q6kxl-dual3090-1m` for client compatibility. The recommended weights are Unsloth Dynamic v3.5 UD-Q6_K.

## Ground rules

- Shell: **Windows PowerShell 5.1** unless a step says cmd. PowerShell 5.1 doesn't support `&&`; run one command per line.
- Root folder: `$R = "C:\strata"`. If your user wants another folder, set `$env:STRATA_ROOT` and rewrite every `C:/strata` path in the run config.
- **Never** change GPU power limits, clocks, fan curves or vBIOS. None of that is needed.
- **Never** expose port 8090 to the internet. The server runs with `--no-api-key`.
- **Ask your user before** stopping any other GPU process, installing drivers, or opening a firewall port.
- Don't raise `FNX_PF_ROWS` above `2048` with the 1M context. 4096 (with `FNX_PF_QSA_ROWS=128`) leaves **0 MiB free VRAM** on both cards.
- Don't set `FNX_KV8=0` (f16 K/V won't fit 1M) or `FNX_RING_F32=1` (~30% slower decode) unless your user asks.
- Don't delete model files you didn't download in this session.
- After Strata is fully loaded (engine **and** vision process), each card must show **at least 200 MB free** in nvidia-smi. Below 200 MB: stop and report, then fall back in this order: CPU vision config, `--batch 1`, shorter context.
- The engine's own `VRAM free` startup line can read **0** on the vision card with GPU vision. That is expected. nvidia-smi is the check.

## Step 0: Check the hardware and drivers
```powershell
nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version --format=csv,noheader
```
**EXPECT:** exactly two lines, each `NVIDIA GeForce RTX 3090, 24576 MiB`. Memory used should be **under 1000 MiB** on each card, and the driver
should support CUDA 13.3 (tested: `617.24`). If more VRAM is in use, ask your user to close the GPU apps (for example LM Studio).

```powershell
& "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin\nvcc.exe" --version
cmake --version
ninja --version
py -3.13 --version
git --version
Test-Path "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
```
**EXPECT:** `release 13.3`, CMake ≥ 3.24 (the engine's minimum; tested 4.4.4), Ninja (tested 1.13.2), `Python 3.13.x`, git, and `True`.
If something's missing, install it with winget: `Nvidia.CUDA` (13.3), `Kitware.CMake`, `Ninja-build.Ninja`, `Python.Python.3.13`, `Git.Git`,
`Microsoft.VisualStudio.2022.BuildTools` (with the "Desktop development with C++" workload). Installers may need admin rights, so ask your user.

## Step 1: Clone
```powershell
New-Item -ItemType Directory -Force C:\strata, C:\strata\runs, C:\strata\launch, C:\strata\models | Out-Null
git clone https://github.com/xglitch77/Strata-dual3090.git C:\strata\src
```
**VERIFY:** `Test-Path C:\strata\src\contrib\reb-dual3090\dual-q6-1m-vision.json` → `True`. `Test-Path C:\strata\src\engine\src\split\tools\qsa_select_test.cu` → `True`.
`Test-Path C:\strata\src\contrib\reb-dual3090\conv_emb.py` → `True`. `Test-Path C:\strata\src\contrib\reb-dual3090\build_vision_cuda.bat` → `True`.

## Step 2: Python venv
```powershell
cd C:\strata
py -3.13 -m venv venv
.\venv\Scripts\python.exe -m pip install -U pip "huggingface_hub[cli]"
.\venv\Scripts\python.exe -m pip install -r src\terminal\requirements.txt gguf==0.19.0
```
**VERIFY:** `.\venv\Scripts\python.exe -c "import numpy, gguf, jinja2, regex, PIL; print('ok', numpy.__version__)"` → `ok 2.5.3` (or the pinned version for your Python).

## Step 3: Download the model files (~51 GB of UD-Q6_K shards, plus mmproj and the MTP GGUF)
```powershell
cd C:\strata
.\venv\Scripts\hf.exe download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q6_K/*" "mmproj-F16.gguf" "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf" --local-dir models\unsloth\Qwen4-35B-A3B-GGUF
```
**VERIFY:**
```powershell
Get-ChildItem models\unsloth\Qwen4-35B-A3B-GGUF\UD-Q6_K -File | Select-Object Name, Length
Test-Path models\unsloth\Qwen4-35B-A3B-GGUF\mmproj-F16.gguf
Test-Path models\unsloth\Qwen4-35B-A3B-GGUF\MTP\mtp-Qwen4-35B-A3B-Q8_0.gguf
```
**EXPECT:** `Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf  29186981984`, `Qwen4-35B-A3B-UD-Q6_K-00002-of-00002.gguf  21760487616`,
and both `Test-Path` lines `True`. `mmproj-F16.gguf` is 899283200 B. If the sizes differ, Unsloth has re-published the files. Tell your user; the build may still work, but the benchmarks won't match exactly.

UD-Q6_K_XL is the previous / alternative quant (`UD-Q6_K_XL/` on Hugging Face). It already has a Q8_0 embedding. Use `dual-q6-1m-vision-xl.json` with CPU vision if your user asks for it.

## Step 3b: Convert the token embedding (required)
Stock v3.5 UD-Q6_K stores `token_embd.weight` as Q6_K. The engine requires Q8_0.
```powershell
cd C:\strata
.\venv\Scripts\python.exe src\contrib\reb-dual3090\conv_emb.py --shard1 models\unsloth\Qwen4-35B-A3B-GGUF\UD-Q6_K\Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf --out-dir models\qwen4-q6k-embq8
```
**EXPECT:** a `requant relative RMSE` line around `0.005`, `wrote ... 29310148704`, and `part2 hard-linked` or `part2 copied`.
**VERIFY:** `Get-ChildItem models\qwen4-q6k-embq8 | Select Name, Length` → converted shard 1 `29310148704`, shard 2 `21760487616`.

## Step 4: MTP draft layer
```powershell
cd C:\strata
$mtp = "models\unsloth\Qwen4-35B-A3B-GGUF\MTP\mtp-Qwen4-35B-A3B-Q8_0.gguf"
.\venv\Scripts\python.exe src\terminal\tools\qwen4_mtp_rt.py --gguf $mtp --out models\mtp-rt-q4_0 --experts q4_0
.\venv\Scripts\python.exe src\contrib\reb-dual3090\mtp_rt_sfnx.py --rt models\mtp-rt-q4_0 --gguf $mtp --out models\mtp-rt-sfnx-1207
Copy-Item -Force src\contrib\reb-dual3090\data\draft_vocab.bin models\mtp-rt-sfnx-1207\draft_vocab.bin
```
**EXPECT:** the second script prints `OK models\mtp-rt-sfnx-1207 <n> dense tensors`.
**VERIFY:** `Get-ChildItem models\mtp-rt-sfnx-1207 | Select Name, Length` → `dense.bin 69106688`, `experts-q4_0.bin 452984832`, `draft_vocab.bin 162100`, `dense.txt` present.
If `mtp_rt_sfnx.py` fails with an `assert e.size == NE * blob` error, step 1 didn't write Q4_0 experts. Report it.

## Step 5: Tokenizer folder
```powershell
cd C:\strata
.\venv\Scripts\python.exe src\terminal\tools\strata_tokenizer.py --gguf models\unsloth\Qwen4-35B-A3B-GGUF\UD-Q6_K\Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf --out models\tokenizer-qwen4-dual
Copy-Item -Force src\contrib\reb-dual3090\chat_template.jinja models\tokenizer-qwen4-dual\chat_template.jinja
```
**VERIFY:** `Get-ChildItem models\tokenizer-qwen4-dual | Select Name, Length` → `merges.txt 3600844`, `vocab.json 5737005`, `token_type.json 744960`,
`tokenizer.json`, `chat_template.jinja 11742`.

## Step 6: Build the engine and vision encoders (cmd)
```powershell
cmd /c "set STRATA_ROOT=C:\strata&& C:\strata\src\contrib\reb-dual3090\build_split.bat"
cmd /c "set STRATA_ROOT=C:\strata&& C:\strata\src\contrib\reb-dual3090\build_vision_cuda.bat"
cmd /c "set STRATA_ROOT=C:\strata&& C:\strata\src\contrib\reb-dual3090\build_vision.bat"
```
These can take 10–40 minutes. If the build fails with out-of-memory errors, edit `-j 8` to `-j 4` in `build_split.bat` and rerun it (it resumes).
**VERIFY:** `Test-Path C:\strata\bld-split\src\split\strata-split-2.exe` → `True` (~23.9 MB). `Test-Path C:\strata\bld-vision-cuda\bin\strata-vision.exe` → `True`.
`Test-Path C:\strata\bld-vision\bin\strata-vision.exe` → `True`.

GPU vision is the default. The CPU encoder is the fallback when a card is short of VRAM.

### Step 6b (optional): kernel equality test
This compiles `engine\src\split\tools\qsa_select_test.cu` with the same nvcc flags as `kernels_p5.cu.obj` in `C:\strata\bld-split\build.ninja`
(the DEFINES, INCLUDES and FLAGS lines). Running it prints one `same` line per case and finally `all equal`. Any `DIFF` means stop and report.

## Step 7: Install the config and launchers
```powershell
Copy-Item -Force C:\strata\src\contrib\reb-dual3090\dual-q6-1m-vision.json C:\strata\runs\
Copy-Item -Force C:\strata\src\contrib\reb-dual3090\dual-q6-1m-vision-cpu.json C:\strata\runs\
Copy-Item -Force C:\strata\src\contrib\reb-dual3090\dual-q6-1m-vision-xl.json C:\strata\runs\
Copy-Item -Force C:\strata\src\contrib\reb-dual3090\Start-StrataDual-1M.ps1, C:\strata\src\contrib\reb-dual3090\Stop-StrataDual.ps1 C:\strata\launch\
```
**VERIFY:** `(Get-Content C:\strata\runs\dual-q6-1m-vision.json -Raw | ConvertFrom-Json).model_name` → `qwen4-35b-a3b-q6kxl-dual3090-1m`.
Then check that every path in the config exists:
```powershell
$c = Get-Content C:\strata\runs\dual-q6-1m-vision.json -Raw | ConvertFrom-Json
@($c.exe, $c.args[1], $c.args[3], $c.args[5], $c.tokenizer, $c.vision.exe, $c.vision.mmproj) | ForEach-Object { "{0}  {1}" -f (Test-Path $_), $_ }
```
**EXPECT:** every line starts with `True`. Set `vision.threads` to the CPU's logical core count: `(Get-CimInstance Win32_Processor).NumberOfLogicalProcessors`.
Default `vision.cuda_device` is 0. Put vision on the card that is **not** driving the display (`nvidia-smi --query-gpu=index,display_active --format=csv`). If GPU0 drives the display, set `cuda_device` to 1 and tell your user.

If your user does not have enough VRAM for GPU vision, copy `dual-q6-1m-vision-cpu.json` over `C:\strata\runs\dual-q6-1m-vision.json` before starting.

## Step 8: Start and verify
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File C:\strata\launch\Start-StrataDual-1M.ps1
```
**EXPECT:** `Ready after N s: http://127.0.0.1:8090/v1` (N ≈ 25 warm, up to ~180 cold). The ready line should say `GPU vision` with the default config.
**VERIFY:**
```powershell
(Invoke-RestMethod http://127.0.0.1:8090/v1/models).data.id
Select-String -Path C:\strata\runs\dual-q6-1m.log -Pattern 'K/V pool' | Select-Object -Last 1
nvidia-smi --query-gpu=index,memory.used,memory.total,memory.free --format=csv
```
**EXPECT:** `qwen4-35b-a3b-q6kxl-dual3090-1m`, and a log line containing `context 1048576, MTP K=4`, `2 slot(s)`, `2 cards, sums between them fp16`,
`K/V pool (int8) 1047936 positions free`. The engine `VRAM free` line may show `0` on the vision card; that is expected with GPU vision.
nvidia-smi **memory.free** must be at least **200 MB** on each card after the vision process is up.
If a card is under 200 MB free, stop and report. Fall back in this order: CPU vision config (`dual-q6-1m-vision-cpu.json`), `--batch 1`, shorter context.

```powershell
$b = '{"model":"qwen4-35b-a3b-q6kxl-dual3090-1m","messages":[{"role":"user","content":"List the first 12 Fibonacci numbers, comma separated."}],"max_tokens":100,"temperature":0}'
(Invoke-RestMethod http://127.0.0.1:8090/v1/chat/completions -Method Post -ContentType 'application/json' -Body $b).choices[0].message.content
Select-String -Path C:\strata\runs\dual-q6-1m.log -Pattern 'tok/s' | Select-Object -Last 1
```
**EXPECT:** the answer contains `0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89` (or the same starting at 1), and the log shows roughly **400+ tok/s** on this short prompt.

## Step 9: Stop when asked
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File C:\strata\launch\Stop-StrataDual.ps1
```
**VERIFY:** `nvidia-smi --query-gpu=memory.used --format=csv,noheader` shows both cards back under ~1000 MiB.

## Environment variables the engine reads (relevant ones)

| Var | Set here | Allowed | Effect |
|---|---|---|---|
| `FNX_MTP_EXPERTS` | `q4_0` | `q2_0`, `q4_0` | Format of the draft layer's experts. Must be `q4_0` for `mtp_rt_sfnx.py` output. |
| `FNX_ARENA` | `0` | `0`, `1` | `0` = no expert arena. Required with `FNX_EXPERT_RAM_GIB=off`. |
| `FNX_EXPERT_RAM_GIB` | `off` | GiB or `off` | `off` = every routed expert in VRAM. |
| `FNX_EXPERT_PROFILE` | not set | path | Only read when the expert RAM cache is on. Not needed here. |
| `FNX_PF_ROWS` | `2048` | multiple of 16, 16–8192 | Prefill chunk rows. **Keep 2048** with 1M. |
| `FNX_ATTN_VEC` | `1` in the 1M JSON | `0`, `1` | `1` = 16-byte int8 K/V loads in decode attention. Engine default is off. The 1M configs turn it on. |
| `FNX_PF_QSA_ROWS` | not set | positive multiple of 16 | QSA prefill score buffer rows. Only matters if you change `FNX_PF_ROWS`. |
| `FNX_QSA_V1` | not set | `1` | Old QSA decode kernels. Same output, slower at long context. |
| `FNX_QSA_DENSE` | not set | `1` | Skips the QSA selection (every position kept). Not tested in this build; leave it unset. |
| `FNX_RING_F32` | not set | `0`, `1` | fp32 sums between the cards (~30% slower decode). |
| `FNX_KV8` | not set (=1) | `0`, `1` | `0` = f16 K/V; 1M won't fit. |
| `FNX_KV_HEADSPLIT` | `1` in the 1M JSON | `0`, `1` | `1` = K/V cache split by KV head instead of by position. Engine default is off. The 1M configs turn it on. See `docs/experiments/FNX_KV_HEADSPLIT.md`. |
| `FNX_SHORT_PF_MAX` | not set (=128) | `0` or a positive token count | Prompt segments of at most this many tokens use the graph-captured `window()` + `draft()` path. `0` disables it. |
| `FNX_CKPT_MIN` | not set (=256) | `0` or a token index | Last-turn checkpoints below this index are skipped. `0` restores the old behaviour. |
| `FNX_PF_TIMING` | not set | `1` | Logs short-window prefill time and a session-read breakdown. |
| `FNX_IDX_ONCE` | not set | `1` | Convert QSA indexer bf16 weights to f32 once per attention layer per prefill pass, reusing the existing `widx` scratch. Default off. Bit-exact vs the per-chunk conversion. See `docs/experiments/FNX_IDX_ONCE.md`. |
| `CUDA_VISIBLE_DEVICES` | `0,1` (launcher) | | Both 3090s, in bus order. |
| `STRATA_ADMIT_SHORT_FIRST` | `256` (1M launcher) | token count | Server option, read at import. A new prompt of at most this many tokens goes before longer queued prefills. Server default is 0. |

## What not to do
- Don't run two servers on port 8090. The launcher checks `/v1/models` first.
- Don't point `--native` at shard 2. Point it at the converted UD-Q6_K shard 1 in `models\qwen4-q6k-embq8\` (or at UD-Q6_K_XL shard 1 if your user chose that fallback).
- Don't skip `conv_emb.py` for UD-Q6_K. The stock file's token embedding is Q6_K; the engine requires Q8_0.
- Don't add `Start-StrataDual-1M.ps1` to startup or a scheduled task unless your user asks.
- GPU vision is the default. Keep `mmproj-F16.gguf` on the GPU unless a card is under 200 MB free after load, the user is on UD-Q6_K_XL, or the display card is the only one with headroom. Then use the CPU vision config.
