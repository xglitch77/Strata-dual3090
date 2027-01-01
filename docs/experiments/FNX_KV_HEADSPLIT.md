# FNX_KV_HEADSPLIT: K/V cache by KV head

Engine default: off. Unset or `0`, the two-card engine keeps the existing position split. `FNX_KV_HEADSPLIT=1` turns the head split on. The flag is read once at engine start. Restart the server after changing it. CUDA graphs capture whichever layout was selected at warmup.

The dual RTX 3090 1M configs (`contrib/reb-dual3090/dual-q6-1m-vision.json` and the CPU / XL fallbacks) set `FNX_KV_HEADSPLIT=1`. Other setups stay on the position split unless they set the flag.

## What it changes

Qwen4-35B-A3B full attention has 16 query heads and 2 KV heads. Today each card holds both KV heads for half of the positions (blocks of 4, card `j % 2`). Every card therefore attends over half the positions for every query head, then the two cards merge partial softmax states on the attention ring.

With `FNX_KV_HEADSPLIT=1`:

- Card 0 holds KV head 0 and query heads 0–7 for **every** position.
- Card 1 holds KV head 1 and query heads 8–15 for **every** position.
- Each card finishes attention for its own heads. The partial-softmax merge is skipped.
- Q, K and V projections stay replicated on both cards, so the activation buffers keep their current shapes. Only the cache layout, the append, the attention kernels and the QSA cell list change.

The recurrent layers, the two fp16 ring sums per layer, MTP draft weights, and the output-head split are unchanged.

### Page size (VRAM)

A page still holds 192 positions and 11 slots (10 attention layers + the draft layer).

| Layout | Local rows / page | KV heads / row | K (or V) values / page |
|---|---:|---:|---:|
| Position split | 96 | 2 | 96 × 2 × 256 |
| Head split | 192 | 1 | 192 × 1 × 256 |

Those products are equal, for f16 and for int8 with per-position f16 scales. Pooled QSA keys stay 48 × 128 f16 on every card. **Per-card KV pool bytes are unchanged.** The engine refuses to start if that equality ever fails.

Q and K/V projection weights stay the full tensors on both cards, so weight VRAM is also unchanged. Production free VRAM should stay flat (delta 0 MiB), not grow.

### QSA selection

The indexer is already replicated: every card writes the same pooled keys and scores the same blocks. With the position split, `k_idx_select` / `k_idx_select_v2` then keep only the blocks this card owns and rewrite them as local rows.

With the head split both cards keep **every** selected block and write **global** positions `j * 4 + m`. The radix select and the tie rule are the same; only the ownership filter and the index rewrite change. Dense rows (`n_cells = -1`, at most 512 visible blocks) attend positions `0 .. p` on both cards. Both cards therefore attend the same positions.

### Paths covered

| Path | Head-split behaviour |
|---|---|
| int8 K/V (`FNX_KV8` default) and f16 (`FNX_KV8=0`) | Same page bytes; append writes this card's head at local row = position |
| Decode `k_attn_part` | Grid Z is this card's KV heads; `kv0` selects the matching query heads |
| Decode `k_attn_part_vec` (`FNX_ATTN_VEC=1`) | Same launch change; 16-byte loads use the head-split row stride (`nkv * HD`, still 16-byte aligned) |
| Prefill `k_pf_attn` (tensor cores) | One block per local KV head; writes a complete partial; `k_pf_attn_local` applies the gate |
| Prefill `k_pf_attn_i8` | Same; Q rows and output heads use the global KV head |
| `FNX_PF_ATTN_DEC` | Uses the decode `attn()` path above |
| MTP `--spec 4` verify windows and the draft layer | Same `kv_append` / `attn_part_lanes` / `attn_finish`; draft slot uses the same page layout |
| `--batch 2` | Lane page tables keep the card's `nkv` / `hs`; each lane's QSA list is global |
| Short-prompt CUDA graphs (`FNX_SHORT_PF_MAX`) | Capture the head-split kernels if the flag was set at start |
| Conversation cache / checkpoints | Save and restore whole pages; page size is unchanged, contents follow the process layout. Do not restore a cache across a flag change (restart instead) |
| Vision prompts | Prefill and decode go through the paths above |

There is no `FNX_ATTN_TC` flag in this split engine. Prefill attention is already the tensor-core path (`k_pf_attn`, and `k_pf_attn_i8` when that default is on).

### Gating

The engine refuses to start, with a message, when:

- `FNX_KV_HEADSPLIT` is set to anything other than `0` or `1`
- the value is `1` and the binary is not a two-card build
- `NKVH` is not divisible by the card count
- the 27B build is used

Unset or `0` leaves the position-split kernels, launches, page rows and QSA local indices exactly as they were.

## Numerics

Greedy output is **not** guaranteed to be byte-identical to the position split.

- Position split: each card runs online softmax over its half of the positions (16 split-K pieces), then the cards merge `(max, sum, acc)`.
- Head split: one card runs online softmax over **all** attended positions of its heads (still 16 split-K pieces, but each piece covers about twice as many positions).

The Q·K fmaf order inside a chunk, the int8 dequant product, and the gate are the same. The reduction tree is not. Expect occasional greedy token differences, especially once QSA is active. If a reply diverges, keep the flag off for production until the A/B is understood.

`FNX_QSA_DENSE=1` is still available for a dense-attention comparison. There is no extra device-side compare kernel; the A/B recipe below is the check.

## Expected exchanges per decode token

Host-ring traffic on two cards, Qwen4, 40 layers, 10 of them full attention. A "ring sum" is one tagged fp16 exchange of the residual width. An "attention merge" is the extra partial-softmax exchange on a full-attention layer.

| | Position split | Head split |
|---|---:|---:|
| Trunk ring sums (2 per layer) | 80 | 80 |
| Trunk attention merges | 10 | **0** |
| MTP draft ring sums | 2 | 2 |
| MTP draft attention merge | 1 | **0** |
| **Total decode step (trunk + one draft)** | **93** | **82** |

Prefill drops one attention-partial exchange per full-attention layer per chunk. The two residual ring sums per layer stay.

## Compile check (sm_86, CUDA 13.3)

`strata-split-2` built for Qwen4 (`-DSTRATA_SPLIT_Q4=ON`, `-DSTRATA_SPLIT_ARCH=86`) with CUDA 13.3.73. `ptxas -v` on the changed translation units, no spills on these kernels:

| Kernel | Registers | Shared memory | Spills |
|---|---:|---:|---|
| `k_attn_part` | 98 | 42144 B | 0 |
| `k_attn_part_vec` | 114 | 43296 B | 0 |
| `k_attn_own` (new) | 40 | 0 | 0 |
| `k_attn_local` | 40 | 0 | 0 |
| `k_pf_attn` | 127 | dynamic (`AP_SMEM`) | 0 |
| `k_pf_attn_i8` | 147 | dynamic (`AiSmem`) | 0 |
| `k_pf_attn_local` (new) | 18 | 0 | 0 |
| `k_idx_select` | 58 | 9232 B | 0 |
| `k_idx_select_v2` | 64 | 1296 B | 0 |
| `k_kv_append` | 24 | 0 | 0 |
| `k_attn_prep_append` | 32 | 128 B | 0 |

## Measured A/B (dual RTX 3090)

Windows 11, CUDA 13.3, sm_86, Qwen4-35B-A3B UD-Q6_K, 1M context, int8 K/V, MTP `--spec 4`, `--batch 2`, `FNX_ATTN_VEC=1`, `STRATA_ADMIT_SHORT_FIRST=256`.

The run was back to back: flag off, then on, then off again. Decode values are the median of 3. No crashes.

| Case | Flag off (two runs) | `FNX_KV_HEADSPLIT=1` |
|---|---:|---:|
| Short decode | 292.8 / 308.7 tok/s | **314.5 tok/s** |
| Decode at ~10.7K | 279.1 / 291.5 tok/s | **313.4 tok/s** |
| Decode at ~63K | 204.5 / 219.5 tok/s | **235.3 tok/s** |
| ~10.7K prefill | 2084 / 2000 ms | **1887 ms** |
| ~63K prefill | 11803 / 11383 ms | **10822 ms** |
| GPU0 VRAM | | about 2 MiB change |

That is about **+5% / +10% / +11%** decode and **7–8%** faster prefill.

Greedy text is not bit-exact. It diverges within the first 12–150 characters because of the softmax reduction order. Answers stayed coherent on a coding prompt, a ~10.7K completion, ~63K long-context answers, and a vision description. Flag-off output stayed byte-identical to the previous build.

The 1M configs now set `FNX_KV_HEADSPLIT=1`. The engine default stays off when the variable is unset.

## PowerShell A/B (Windows 11, dual RTX 3090)

Rebuild `strata-split-2.exe` after pulling this change (`contrib\reb-dual3090\build_split.bat`). Stop any server on port 8090 first. Keep the rest of the 1M config as it is (`FNX_PF_ROWS=2048`, int8 K/V, `FNX_ATTN_VEC=1`, GPU vision, `--spec 4`, `--batch 2`). Do not set `FNX_KV8=0`.

The shipped 1M JSON sets `FNX_KV_HEADSPLIT=1`, and the server copies config `env` over the process environment. For run A, set `"FNX_KV_HEADSPLIT": "0"` in `runs\dual-q6-1m-vision.json`. For run B, set it back to `"1"`. Compare the two JSON replies, the engine-log decode tok/s lines, and free VRAM.

```powershell
$root = if ($env:STRATA_ROOT) { $env:STRATA_ROOT } else { 'C:\strata' }
$model = 'qwen4-35b-a3b-q6kxl-dual3090-1m'
$log = "$root\runs\dual-q6-1m.log"
$shortPrompt = 'List the first 12 Fibonacci numbers, comma separated.'
# ~10.7K tokens: well past QSA (512 blocks, about 2048 tokens).
$midPrompt = (('The dual RTX 3090 decode path walks QSA-selected KV positions. ' * 800) + "`n`nReply with the single word PONG and nothing else.")
# ~63K tokens.
$longPrompt = (('The dual RTX 3090 decode path walks QSA-selected KV positions. ' * 4700) + "`n`nReply with the single word PONG and nothing else.")

function Stop-IfUp {
    powershell -NoProfile -ExecutionPolicy Bypass -File "$root\launch\Stop-StrataDual.ps1"
}
function Start-Run([bool]$hs) {
    $cfgPath = "$root\runs\dual-q6-1m-vision.json"
    $cfg = Get-Content $cfgPath -Raw | ConvertFrom-Json
    if (-not $cfg.env) { $cfg | Add-Member -NotePropertyName env -NotePropertyValue (@{}) }
    $cfg.env.FNX_KV_HEADSPLIT = $(if ($hs) { '1' } else { '0' })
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
function Get-PrefillLine {
    (Select-String -Path $log -Pattern 'prefill|prompt.*tok/s|read .* tokens' | Select-Object -Last 1).Line
}
function Field($resp, [string]$name) { [string]$resp.choices[0].message.$name }
function Show-Vram {
    nvidia-smi --query-gpu=index,memory.used,memory.total,memory.free --format=csv
}

# ----- A: FNX_KV_HEADSPLIT=0 (position split) -----
Stop-IfUp
Start-Run $false
'A VRAM after load:'; Show-Vram
$aShort = Invoke-Greedy $shortPrompt 100
$aShortTok = Get-DecodeTokS
$aMid = Invoke-Greedy $midPrompt 64
$aMidTok = Get-DecodeTokS
$aMidPf = Get-PrefillLine
$aLong = Invoke-Greedy $longPrompt 64
$aLongTok = Get-DecodeTokS

# ----- B: FNX_KV_HEADSPLIT=1 -----
Stop-IfUp
Start-Run $true
'B VRAM after load:'; Show-Vram
Select-String -Path $log -Pattern 'FNX_KV_HEADSPLIT'
$bShort = Invoke-Greedy $shortPrompt 100
$bShortTok = Get-DecodeTokS
$bMid = Invoke-Greedy $midPrompt 64
$bMidTok = Get-DecodeTokS
$bMidPf = Get-PrefillLine
$bLong = Invoke-Greedy $longPrompt 64
$bLongTok = Get-DecodeTokS

'Same short content: {0}' -f ((Field $aShort 'content') -ceq (Field $bShort 'content'))
'Same short reasoning_content: {0}' -f ((Field $aShort 'reasoning_content') -ceq (Field $bShort 'reasoning_content'))
'Same ~10K content: {0}' -f ((Field $aMid 'content') -ceq (Field $bMid 'content'))
'Same ~10K reasoning_content: {0}' -f ((Field $aMid 'reasoning_content') -ceq (Field $bMid 'reasoning_content'))
'Same ~63K content: {0}' -f ((Field $aLong 'content') -ceq (Field $bLong 'content'))
'Same ~63K reasoning_content: {0}' -f ((Field $aLong 'reasoning_content') -ceq (Field $bLong 'reasoning_content'))
'A short decode: {0}' -f $aShortTok
'B short decode: {0}' -f $bShortTok
'A ~10K decode: {0}' -f $aMidTok
'B ~10K decode: {0}' -f $bMidTok
'A ~10K prefill: {0}' -f $aMidPf
'B ~10K prefill: {0}' -f $bMidPf
'A ~63K decode: {0}' -f $aLongTok
'B ~63K decode: {0}' -f $bLongTok
```

Record, for A and for B:

- greedy `content` and `reasoning_content` (byte compare)
- decode tok/s at short context, ~10K, and ~63K
- prefill time or tok/s at ~10.7K
- `nvidia-smi` free MiB on each card after load (must stay at least 200 MB; expect a 0 MiB pool delta)

The short Fibonacci prompt is the existing smoke check (`0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89`). After the A/B, copy `contrib\reb-dual3090\dual-q6-1m-vision.json` back over `runs\dual-q6-1m-vision.json` so the shipped default (`FNX_KV_HEADSPLIT=1`) is restored.

Also exercise, with the flag on: a vision prompt, a `--batch 2` pair of requests, a conversation-cache restore of a long prefix, and an MTP `--spec 4` decode. Any hang, ring timeout, or garbage text means leave the flag off and report it.

## Risks

- Reduction order changes, so greedy text may differ. That is expected; silent NaNs or a ring timeout are not.
- A conversation parked under one layout must not be restored under the other. Restart after changing the flag.
- Head-split decode walks about twice as many positions per card (all selected positions, one KV head) as the position split (half the positions, two KV heads). Bytes read per card stay similar; the merge latency goes away. The measured dual 3090 gain is the table above.
- `k_attn_own` and `k_pf_attn_local` are new. They use the same HD-thread combine as the existing local/merge kernels.
- CUDA graphs: set the flag before the process starts.
