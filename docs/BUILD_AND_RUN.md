# Build and run: Strata Dual RTX 3090 Edition (Windows 11)

This guide gets you from a clean Windows 11 PC with two RTX 3090s to Qwen4-35B-A3B UD-Q6_K_XL serving a **1,048,576-token** context
on `http://127.0.0.1:8090/v1`. Plan on about an hour, mostly downloads and the CUDA build.

Everything goes under one folder, **`C:\strata`**. Using a different folder is fine: set `STRATA_ROOT` and edit the paths in the run config to match.

```text
C:\strata\
  src\                      this repository (git clone)
  venv\                     Python virtual environment
  models\unsloth\Qwen4-35B-A3B-GGUF\   the downloaded GGUFs
  models\mtp-rt-q4_0\       MTP draft layer, step 1 (intermediate)
  models\mtp-rt-sfnx-1207\  MTP draft layer for the split engine (used at run time)
  models\tokenizer-qwen4-dual\
  bld-split\                engine build (strata-split-2.exe)
  bld-vision\               CPU vision encoder build (strata-vision.exe)
  runs\                     run config, logs, pid file
  launch\                   start/stop scripts
```

---

## 1. Prerequisites

These are the exact versions on the reference machine. Newer versions will probably work, but these are the tested ones.

| What | Tested version | Notes |
|---|---|---|
| Windows | Windows 11 Home 26H2, build 26300.10253 | Home is fine. No WSL needed. |
| NVIDIA driver | **617.24** | Any driver that supports CUDA 13.3. |
| CUDA Toolkit | **13.3** (nvcc V13.3.73) | Default install path `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3` |
| Visual Studio Build Tools 2022 | **17.14** (MSVC 14.44.35207) | Install the "Desktop development with C++" workload. |
| CMake | 4.4.4 | `winget install Kitware.CMake` |
| Ninja | 1.13.2 | `winget install Ninja-build.Ninja` (or `pip install ninja`) |
| Python | **3.13.15** (64-bit) | `winget install Python.Python.3.13` |
| Git | 2.54 | `winget install Git.Git` |
| Hugging Face CLI | any recent | `pip install -U "huggingface_hub[cli]"` |
| RAM | 64 GB tested | The vision projector and the conversation cache (up to 16 GiB) live in system RAM. |
| Disk | ~60 GB free on an NVMe SSD | The Q6_K_XL shards alone are 52.2 GB. |

**GPUs:** two RTX 3090s (24 GB, sm_86). Nothing else should be using VRAM when you start: close LM Studio, games and similar apps.
The launcher refuses to start if GPU0 has more than 2,500 MiB in use or GPU1 more than 1,000 MiB.

---

## 2. Get the code

```powershell
mkdir C:\strata; cd C:\strata
git clone https://github.com/xglitch77/Strata-dual3090.git src
mkdir runs, launch, models
```

## 3. Python environment

```powershell
cd C:\strata
py -3.13 -m venv venv
.\venv\Scripts\python.exe -m pip install -U pip
.\venv\Scripts\python.exe -m pip install -r src\terminal\requirements.txt gguf==0.19.0
```

The reference venv held exactly: certifi 2026.10.19, charset-normalizer 3.5.1, colorama 0.4.6, gguf 0.19.0, idna 3.20, Jinja2 3.1.6,
MarkupSafe 3.0.3, numpy 2.5.3, pillow 13.0.0, psutil 7.2.2, PyYAML 6.0.3, regex 2026.9.10, requests 2.34.2, tqdm 4.70.1, truststore 0.10.5,
and urllib3 2.8.0.

## 4. Get the model files

All the model files come from **[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)** on Hugging Face:

| File | Size | Used for |
|---|---:|---|
| `Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf` | 30,450,999,392 B | the model (shard 1; the engine finds shard 2 next to it) |
| `Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf` | 21,760,487,616 B | the model (shard 2) |
| `mmproj-F16.gguf` | 899,283,200 B | vision projector (CPU) |
| `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` | — | MTP draft layer source (Unsloth's Dec 7, 2026 update) |

```powershell
cd C:\strata
.\venv\Scripts\hf.exe download unsloth/Qwen4-35B-A3B-GGUF --include "*UD-Q6_K_XL*" "mmproj-F16.gguf" "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf" --local-dir models\unsloth\Qwen4-35B-A3B-GGUF
```

> TODO(maintainer): check whether the Q6_K_XL shards sit in a `UD-Q6_K_XL/` subfolder of the Hugging Face repo. If they do, move both shards
> up into `models\unsloth\Qwen4-35B-A3B-GGUF\` so the paths in the run config work. The sizes above are the ones that were benchmarked.

**No main-model conversion is needed.** The split engine reads the Unsloth file directly with `--native`.

### 4a. Build the MTP draft layer (two steps plus the vocabulary)

```powershell
cd C:\strata
$mtp = "models\unsloth\Qwen4-35B-A3B-GGUF\MTP\mtp-Qwen4-35B-A3B-Q8_0.gguf"
# step 1: Strata's MTP runtime folder with Q4_0 experts
.\venv\Scripts\python.exe src\terminal\tools\qwen4_mtp_rt.py --gguf $mtp --out models\mtp-rt-q4_0 --experts q4_0
# step 2: the split engine's draft-layer folder (adds the QSA indexer, regroups the experts)
.\venv\Scripts\python.exe src\contrib\reb-dual3090\mtp_rt_sfnx.py --rt models\mtp-rt-q4_0 --gguf $mtp --out models\mtp-rt-sfnx-1207
# step 3: the 40,525-token draft vocabulary the benchmarks used
copy src\contrib\reb-dual3090\data\draft_vocab.bin models\mtp-rt-sfnx-1207\draft_vocab.bin
```

When it's done, `models\mtp-rt-sfnx-1207\` should hold `dense.bin` (69,106,688 B), `dense.txt`, `experts-q4_0.bin` (452,984,832 B) and `draft_vocab.bin` (162,100 B).

> TODO(maintainer): the flags for step 1 (`--experts q4_0`) were worked out from what `mtp_rt_sfnx.py` asserts (Q4_0 expert blobs). They weren't
> recorded when the reference folder was built, so compare your file sizes against the ones above.

### 4b. Tokenizer folder

```powershell
.\venv\Scripts\python.exe src\terminal\tools\strata_tokenizer.py --gguf models\unsloth\Qwen4-35B-A3B-GGUF\Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf --out models\tokenizer-qwen4-dual
Copy-Item -Force src\contrib\reb-dual3090\chat_template.jinja models\tokenizer-qwen4-dual\chat_template.jinja
```

The reference folder holds `merges.txt` (3,600,844 B), `vocab.json` (5,737,005 B), `token_type.json` (744,960 B), `tokenizer.json` (536 B) and
`chat_template.jinja` (11,742 B, the contrib version that maps `reasoning_effort`).

---

## 5. Build

Open a normal **cmd** window. The scripts load the MSVC environment themselves.

```bat
set STRATA_ROOT=C:\strata
C:\strata\src\contrib\reb-dual3090\build_split.bat
C:\strata\src\contrib\reb-dual3090\build_vision.bat
```

That's the same as running these commands by hand:

```bat
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
cd /d C:\strata\src
cmake -S engine -B ..\bld-split -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 ^
  -DSTRATA_BUILD_SPLIT=ON -DSTRATA_SPLIT_Q4=ON -DSTRATA_SPLIT_DF2=OFF -DSTRATA_SPLIT_ARCH=86 -DSTRATA_BUILD_TESTS=OFF ^
  -DCMAKE_CUDA_COMPILER="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.3/bin/nvcc.exe"
cmake --build ..\bld-split --target strata-split-2 -j 8 -- -k 0
cmake -S terminal\tools\vision -B ..\bld-vision -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_PORTABLE=OFF
cmake --build ..\bld-vision --target strata-vision -j 8
```

The results are `C:\strata\bld-split\src\split\strata-split-2.exe` (about 23.9 MB) and `C:\strata\bld-vision\bin\strata-vision.exe`.
The CUDA build takes a while. If it runs out of RAM, use `-j 4` (the reference build used `-j 4`).

`STRATA_PORTABLE=OFF` tunes the vision encoder for **your** CPU, so build it on the machine that will run it.

---

## 6. Run config and launch scripts

```powershell
copy C:\strata\src\contrib\reb-dual3090\dual-q6-1m-vision.json C:\strata\runs\
copy C:\strata\src\contrib\reb-dual3090\Start-StrataDual-1M.ps1 C:\strata\launch\
copy C:\strata\src\contrib\reb-dual3090\Stop-StrataDual.ps1 C:\strata\launch\
```

`runs\dual-q6-1m-vision.json` (key fields):

```json
{
  "exe": "C:/strata/bld-split/src/split/strata-split-2.exe",
  "args": ["--native", "C:/strata/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf",
           "--mtp", "C:/strata/models/mtp-rt-sfnx-1207",
           "--draft-vocab", "C:/strata/models/mtp-rt-sfnx-1207/draft_vocab.bin",
           "--max-context", "1048576", "--spec", "4",
           "--conversation-cache-mib", "16384", "--batch", "1", "--vision"],
  "env": { "FNX_MTP_EXPERTS": "q4_0", "FNX_ARENA": "0", "FNX_EXPERT_RAM_GIB": "off", "FNX_PF_ROWS": "2048" },
  "cwd": "C:/strata/runs",
  "model_name": "qwen4-35b-a3b-q6kxl-dual3090-1m",
  "log": "C:/strata/runs/dual-q6-1m.log",
  "host": "127.0.0.1", "port": 8090,
  "tokenizer": "C:/strata/models/tokenizer-qwen4-dual",
  "gpu": [0, 1],
  "vision": { "exe": "C:/strata/bld-vision/bin/strata-vision.exe",
              "mmproj": "C:/strata/models/unsloth/Qwen4-35B-A3B-GGUF/mmproj-F16.gguf",
              "model": "C:/strata/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf",
              "max_tokens": 4096, "min_tokens": 1024, "threads": 16 },
  "reasoning_effort": "medium",
  "reasoning_loop_recovery": "wrap"
}
```

- `vision.threads`: set it to your CPU's logical core count (16 on the i9-11900KF).
- `reasoning_effort`: the default thinking level when a client doesn't send one.
- `reasoning_loop_recovery`: `"wrap"` is set in this 1M config, and in the other dual Qwen4 templates in `contrib/reb-dual3090/`. Qwen4 long-context thinking-block loop detection and this mode are included, ported from upstream PRs #8215, #9411, and #9103. When the thinking repeats whole passages, the server closes it with a short wrap-up on the same KV prefix and lets the answer continue. Thinking that does not repeat is not cut.

### Start / stop

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File C:\strata\launch\Start-StrataDual-1M.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File C:\strata\launch\Stop-StrataDual.ps1
```

Startup takes about 25 s on the reference machine once the files are in the OS cache, and 1–3 minutes on a cold start. The engine log should show:

```text
sfnx: ... context 1048576, MTP K=4, lookup 15, 1 slot(s); 2 cards, sums between them fp16; K/V pool (int8) 1048896 positions free; VRAM free 520 / 484 MiB
```

The launcher binds to `127.0.0.1`. To reach Strata from other devices on your LAN, change `'--host','127.0.0.1'` to `'0.0.0.0'` in the script
**and** add a Windows Firewall rule for TCP 8090 that only allows your local subnet. There is **no API key** (`--no-api-key`), so never expose the port to the internet.

## 7. Test it

```powershell
curl.exe http://127.0.0.1:8090/v1/models
```
The response should list `qwen4-35b-a3b-q6kxl-dual3090-1m`.

```powershell
curl.exe http://127.0.0.1:8090/v1/chat/completions -H "Content-Type: application/json" -d "{\"model\":\"qwen4-35b-a3b-q6kxl-dual3090-1m\",\"messages\":[{\"role\":\"user\",\"content\":\"List the first 12 Fibonacci numbers, comma separated.\"}],\"max_tokens\":100,\"temperature\":0}"
```

The decode speed shows up in `C:\strata\runs\dual-q6-1m.log` on a line like
`prompt 35 tokens = 0 reused + 35 read in ... ms, 42 generated in ... ms (4xx.x tok/s), drafts ...`.
To try images, send an OpenAI `image_url` part with a `data:`, `http(s)` or `file:///C:/...` URL. There's also a chat page at `http://127.0.0.1:8090/`.

---

## 8. Thermals ⚠️

Long prefills (hundreds of thousands of tokens) hold both cards near full power for minutes. On the reference tower the **top card's
GDDR6X memory junction reached 108 °C** (the throttle point is around 110 °C), and the core peaked at 83 °C with the hotspot at 96 °C.
The top card pulls in hot air from the backplate of the card below.

- Make sure there's strong case airflow. An aggressive fan curve on the GPUs helps too (the reference machine reaches 100% fan by 60 °C).
- Watch the memory junction temperature (HWiNFO shows it as "GPU Memory Junction Temperature").
- If you run 1M-token prompts back to back, let the memory cool below ~95 °C between them.

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| Launcher says "GPU n already has … MiB in use" | Close or unload whatever holds VRAM (LM Studio, games, browsers with GPU acceleration), then start again. |
| Server exits during start with a CUDA out-of-memory error | Something else took VRAM, or `FNX_PF_ROWS` was raised. Keep `FNX_PF_ROWS=2048` with the 1M pool. |
| `FNX_PF_ROWS: a multiple of 16 from 16 to 8192` | Fix the value in the config. |
| `context full` / `the K/V pool is full` | The prompt plus `max_tokens` is over 1,048,576 tokens. Trim the prompt. |
| Decode is ~15% slower than the tables | Check the memory clock under load. Set "CUDA – Force P2 State" to **Off** in the NVIDIA driver profile (nvidiaProfileInspector), and check that any vendor tuning app (e.g. Alienware Command Center) actually applied its clocks. |
| Long-context decode looks like the "stock" column | Make sure `FNX_QSA_V1` isn't set and you're running the exe you just built. |
| Images are slow | The CPU encoder takes ~3 s for 300 image tokens and ~30 s for ~2,000. Lower `vision.max_tokens` or raise `vision.threads`. |
| An agent client gets empty answers or ignores the thinking level | Use the contrib `chat_template.jinja` in the tokenizer folder (step 4b). |
| Returning to an old conversation re-reads it | The conversation cache (16 GiB) evicted it. Raise `--conversation-cache-mib` if you have the RAM. |
| `'cmake' is not recognized` / ninja not found | Run the build from a fresh cmd window after installing them, or add them to PATH. |
