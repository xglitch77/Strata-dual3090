# Performance review: Strata Dual RTX 3090 (Qwen4-35B-A3B)

Static review of branch `dual3090` at `fff1a5417` (short-prompt window prefill, conversation-cache room-before-park, faster QSA decode kernels, 1M int8 pool, `--batch 2`, GPU vision). This cloud VM has no RTX 3090 and cannot reach the live Windows box, so every expected gain below is a **hypothesis**. Nothing here is a measured tok/s or TTFT number.

Live production baseline this review must not regress:

- UD-Q6_K v3.5 with `token_embd` re-encoded to Q8_0
- 1,048,576 context, `--batch 2`, MTP `--spec 4`, int8 K/V
- GPU F16 vision on the non-display card
- Short-prompt CUDA-graph path (`FNX_SHORT_PF_MAX=128`, `FNX_CKPT_MIN=256`)
- Served id `qwen4-35b-a3b-q6kxl-dual3090-1m`

Rejected on the live machine (do not re-propose as wins): `FNX_ONEHOP=2`, `--spec 6` / `--spec 8`, `FNX_PFX_ATTN_I8=1`, NVLink.

Already landed (look for further gains on top): 1M pool, faster QSA decode kernels, conversation-cache free-room-before-save, 12 thinned checkpoints, `--batch 2`, short-prompt graph path, GPU vision, Q6_K embQ8.

Hardware notes used while reading the code: 2× RTX 3090 (GA102, sm_86), PCIe 4.0 x8 each, no P2P, +250 MHz VRAM OC already applied by the owner, Windows 11, CUDA 13.3. Half-rate FP16/BF16/TF32 unlock is a separate volatile UEFI stick; findings that need it are marked. Ideas that raise VRAM are marked. Owner-applied clocks, power, fans, and firmware are out of scope for patches.

Config discrepancy: the 1M JSON in this tree uses `--conversation-cache-mib 16384`. The 512K JSON uses `10240`. The live 1M shape named in the review request mentioned `10240`. Confirm which value the running `runs\dual-q6-1m-vision.json` actually has before treating cache-size A/B as a change.

---

## Ranked findings

Each item: what, where, expected effect, risk, effort, VRAM, draft patch.

### P0 — try first (config / env / scheduling; no kernel rewrite)

#### P0.1 Hermes side request stops the solo decode path

**What.** With `--batch 2`, a lone request uses the solo `GEN` path (“the fastest stream”). When a second request arrives, the server STOPs the solo request and continues it in a batch slot (`BGEN` of prompt + tokens already generated). Prefix reuse is intended, but the main chat leaves the solo MTP stream, pays STOP/DONE/BGEN, and then shares windows with the side request.

**Where.** `terminal/serve/server.py` `generate_batched` (docstring ~2236–2243, solo send ~2313–2338, `stop_when=others` ~2355, promotion ~2385–2389). Engine admit interleaves decode during the side prompt read (`engine/src/split/tools/sfnx.cpp` `progress` ~739–749, `admit` ~871–916).

**Expected effect.** Hermes UX: smart-approval / title / compact side requests hitch the main chat. Decode tok/s of the main stream drops for the overlap. TTFT of the side request waits on STOP + re-admit. Hypothesis: tens to hundreds of ms per interruption, plus a slower batched decode until the side request finishes.

**Risk.** Output of a continued greedy solo request should match if the engine reuses the prefix (`RESUME` / reused count). Confirm with a greedy A/B. Scheduling change only.

**Effort.** Medium for a real fix (keep the main chat on solo and run a short side request only after, or start Hermes chats in a batch slot from the first token). Low for measurement.

**VRAM.** Unchanged.

**Draft patch.** None. Measure first (A/B checklist, case H).

#### P0.2 Default `reasoning_effort: medium` becomes Qwen4 `high`

**What.** The dual-3090 chat template maps OpenAI-style `medium` → `high`, `minimal` → `low`, `none` → `off`. The 1M configs set `"reasoning_effort": "medium"`. Hermes often sends `medium` as well. The model therefore sees `Reasoning effort is set to high.` Qwen4’s native levels are `xhigh` / `high` / `low` / `off`; there is no native `medium`.

**Where.** `contrib/reb-dual3090/chat_template.jinja` lines 99–100 and 122. Configs: `contrib/reb-dual3090/dual-q6-1m-vision.json` (`reasoning_effort`). Server fills the config default when the request names none (`terminal/serve/server.py` `with_shared` ~5517–5531). The leftover “reasoning-effort server fixes in review\patches” are **not** in this GitHub tree. What *is* in tree: the template remap, loop-recovery `wrap`, and Qwen4 effort-sentence lowering on recovery (`57b9de04d`, `ba384a0ae`).

**Expected effect.** Hermes UX and wall-clock: more thinking tokens per turn. Decode tok/s of the engine stays the same; time-to-answer grows with thinking length. This is the largest *effective* speed lever that does not touch kernels, if quality stays acceptable at `low`.

**Risk.** Output changes (thinking length and possibly the answer). Gate any default change on a quality suite, not only tok/s.

**Effort.** Low (config / client). Do not silently change the live default.

**VRAM.** Unchanged.

**Draft patch.** None. A/B `reasoning_effort` `low` vs current `medium` (checklist case R).

#### P0.3 Prefill QSA score buffer is 256 MiB per card at 1M

**What.** Prefill allocates

`scores[max(attn_rows=64, qsa_pf_rows=256) × (max_ctx/4)]` floats.

At 1M, `max_ctx/4 = 262144`, so the default is **256 MiB per card**. Decode’s own `qsa_scores` is only `MAXT × (max_ctx/4)` = 16 MiB. The Dec 16 leftover “smaller prefill buffer so 4096 rows fit” lines up with this buffer plus the rest of the 4096-row working set. `FNX_PF_ROWS=4096` + `FNX_PF_QSA_ROWS=128` previously left **0 MiB free**.

**Where.** `engine/src/split/src/prefill.cu` ~387, ~896–903. Decode allocation: `engine/src/split/src/engine.cu` ~254. Group loop: `prefill.cu` ~1696–1702.

**Expected effect.** `FNX_PF_QSA_ROWS=128` halves the score buffer to 128 MiB (saves 128 MiB/card). That is VRAM headroom for GPU vision’s 200 MB floor. It does **not** by itself prove 4096 rows will fit: 4096-row `R`/`xh`/`mixed`/pass buffers scale with `FNX_PF_ROWS`. Prefill QSA launch count doubles if groups shrink from 256 to 128; that can cost a little prefill time.

**Risk.** Per-row QSA math is independent of group size, so picks should stay the same. Confirm greedy equality. Raising `FNX_PF_ROWS` to 4096 remains a VRAM risk; keep 2048 unless nvidia-smi shows ≥200 MB free after load.

**Effort.** Low (env). Measure `FNX_PF_TIMING=1` “prefill buffers on card”.

**VRAM.** Decreases if `FNX_PF_QSA_ROWS` is lowered.

**Draft patch.** None (do not change the live default). A/B case Q.

#### P0.4 Server admit order: long prefill can sit in front of a short Hermes call

**What.** `--batch` takes the control lines one prompt read at a time. Short-first admission is opt-in: `STRATA_ADMIT_SHORT_FIRST` defaults to 0. A long agent prefill that already holds the control lines still runs; a waiting short approval waits for that read (BYIELD exists for a *solo* long read when a shorter request is waiting).

**Where.** `terminal/serve/server.py` ~455–462, `_take_control` ~1997–2023, `YIELDS_MAX` ~1995.

**Expected effect.** Hermes side-request TTFT when a long read is in flight. No change to single-request decode.

**Risk.** A long prefill can be delayed. Output unchanged.

**Effort.** Low (process environment on the server). Example: `STRATA_ADMIT_SHORT_FIRST=256`.

**VRAM.** Unchanged.

**Draft patch.** Documented in the A/B script; launcher default left unchanged.

#### P0.5 Idle P8 wake (~250 ms) dominates spaced short-prompt TTFT

**What.** After ~4 s idle both 3090s drop to P8. Back-to-back short TTFT is ~45 ms; spaced 4 s was ~299 ms after the short-prompt fix. This is driver power-state behaviour.

**Where.** `docs/BENCHMARKS.md` §0a, `docs/BUILD_AND_RUN.md` troubleshooting.

**Expected effect.** Spaced interactive TTFT. Not decode tok/s under load.

**Risk.** Idle power. Owner power-plan choice only. No patch, no clock/fan/firmware change.

**Effort.** None in tree.

**VRAM.** Unchanged.

**Draft patch.** None.

---

### P1 — medium effort, A/B behind flags

#### P1.1 NVIDIA `FNX_PRECAP` is off (batched-window graphs recapture)

**What.** HIP defaults `FNX_PRECAP=1` (measured +18% at 8 users on that path, same bits). NVIDIA defaults `FNX_PRECAP=0` with the comment “off in 0.2.9 (frozen)”. With `--batch 2`, two decoding slots use `verify_rows` graphs keyed by layout. Without precap, a layout change recaptures. Solo decode already warms `win_graphs` / `mtp_graphs` for T=1..16.

**Where.** `engine/src/split/src/engine_common.cu` `precap()` ~252–258, `warm_graphs` ~372–398, `batch_graph_ready` ~274–290.

**Expected effect.** Decode tok/s while two slots run (Hermes overlap). Solo path: little or none. Hypothesis: a few percent on the batched leg, plus fewer hitch frames on layout change.

**Risk.** Bit-exact if graphs match eager kernels. Extra graphs cost VRAM (`FNX_PRECAP_GRAPHS` default 64). Watch the 200 MB floor.

**Effort.** Low (env `FNX_PRECAP=1`). Rebuild not required.

**VRAM.** May rise. Measure nvidia-smi after load.

**Draft patch.** None. A/B case G.

#### P1.2 NVIDIA `FNX_BATCH_DRAFT` is off

**What.** AMD batches every lane’s draft-layer step in one window (comment: 8 users 277 → 345 tok/s, greedy drafts bit-identical). NVIDIA defaults `FNX_BATCH_DRAFT=0` (“split engines there are frozen”).

**Where.** `engine/src/split/src/batch.cpp` ~72–76.

**Expected effect.** Decode while two slots draft. Solo unchanged.

**Risk.** Comment claims bit-identical greedy drafts on AMD; NVIDIA must be re-checked. Output must stay greedy-identical.

**Effort.** Low (env).

**VRAM.** Unchanged expected.

**Draft patch.** None. A/B case G, second knob.

#### P1.3 `FNX_SHORT_PF_MAX=128` leaves 129–255 token prompts on the slow batched path

**What.** Segments ≤128 tokens use graph `window()`+`draft()` in 16-row chunks (short TTFT ~45 ms). A 200-token Hermes turn still takes batched prefill setup. `FNX_CKPT_MIN=256` already skips tiny checkpoints.

**Where.** `engine/src/split/src/prefill.cu` ~1304–1326. `session.cpp` ~237–244.

**Expected effect.** TTFT for prompts just above 128 tokens. Crossover vs batched prefill is unknown; batched path wins once chunks are large.

**Risk.** Short path vs batched path was bit-exact for the ≤128 cases that were tested. Extending the cap needs a new greedy equality check at 160 / 200 / 255 tokens.

**Effort.** Low (env).

**VRAM.** Unchanged.

**Draft patch.** None. A/B case S.

#### P1.4 Decode attention is CUDA-core split-K; int8 K/V loads are scalar

**What.** `k_attn_part` walks QSA-selected positions (at most 2048) with 16 splits. For int8 K/V each thread loads one `int8` and one scale per position into shared memory. Prefill attention uses tensor cores (`k_pf_attn`); decode does not. After QSA, decode attention cost is capped, which is why the Dec 16 QSA work paid off at 1M. Remaining cost is this kernel plus the host ring.

**Where.** `engine/src/split/src/kernels.cu` `k_attn_part` ~519–604, int8 branch ~555–558. QSA keep: `QSA_TOP_K=2048` (`model.hpp` ~61).

**Expected effect.** Long-context decode tok/s. Hypothesis: a few percent if loads vectorize and math stays identical. Tensor-core decode attention would be a larger rewrite and can change outputs.

**Risk.** Vectorized int8 loads can be bit-exact. Tensor-core decode would need a gated flag.

**Effort.** Medium–high.

**VRAM.** Unchanged for vectorized loads.

**Draft patch.** None (needs a GPU equality test).

#### P1.5 Prefill converts QSA indexer bf16 weights to f32 on every attention layer of every chunk

**What.** Each attention layer, each chunk: `k_bf16_f32` over `idx_wq` (512×N) and `idx_wk` (128×N), then f32 `sgemm`. Qwen4 has 10 attention layers (`(l+1)%4==0`). The conversion is repeated for every 2048-row chunk.

**Where.** `engine/src/split/src/prefill.cu` ~1284–1287 (draft) and ~1691–1693 (trunk).

**Expected effect.** Prefill tok/s, especially long prompts. Caching f32 copies would cost VRAM: 640×2048×4 ≈ 5 MiB per layer, ~50 MiB for 10 layers, times two cards if both keep a copy. Tight 1M + GPU vision may not want that. Convert-once into an existing scratch reused across chunks is the VRAM-neutral variant.

**Risk.** Bit-exact if the same f32 values are reused.

**Effort.** Medium.

**VRAM.** Neutral if scratch is reused; rises if every layer keeps a persistent f32 copy.

**Draft patch.** None.

#### P1.6 Host embedding + PLE gather sit on the prefill critical path when tables are not locked

**What.** Token rows are dequantized on the host (`embed_token`, Q8_0). Prefill overlaps the next pass’s embed with the current GPU pass (`prefill.cu` ~1347–1388). PLE reads ~24 scattered rows per token. `lock_tables` keeps `token_embd` and `per_layer_token_embd` in RAM; the log says whether they locked. Unlocked pages drop prefill hard (comment cites 160 vs 2996 tok/s on another box).

**Where.** `engine/src/split/src/model.cpp` ~1425–1433, `engine_common.cu` `embed_token` ~456–474.

**Expected effect.** Prefill tok/s and cold TTFT. Check the engine log line `fnx: token_embd.weight and per_layer_token_embd.weight ... locked`.

**Risk.** None if already locked. Enabling large pages is an OS setting, not a GPU firmware change.

**Effort.** Low to verify; medium to move embed to GPU (VRAM).

**VRAM.** GPU embed would raise VRAM. Keep host embed.

**Draft patch.** None.

#### P1.7 Exact 1M K/V pool + two slots: a long main chat plus a second live context can park a lane

**What.** The 1M pool is sized to the context, not oversized. `make_room` parks idle lanes when pages run short. Two concurrent long contexts can pause or park the older one. `--batch 2` costs ~64 MiB/card and a few extra pages.

**Where.** `sfnx.cpp` `make_room` ~409–423, `pause_one` ~480–494, admit wait ~891–910. Pool comment in `docs/BUILD_AND_RUN.md`.

**Expected effect.** Hermes: a large side request during a long chat can force park/restore (conversation-cache path, ~1.96 s at 450K in the Dec 16 switch test).

**Risk.** Correctness preserved; latency spike.

**Effort.** Measurement first (`K/V pool short` / `paused` in the engine log).

**VRAM.** `--batch 1` returns the second slot’s pages if side requests are rare.

**Draft patch.** None.

#### P1.8 GPU vision encode can overlap text work and contend on the vision card

**What.** Image encode takes `Service.fifo` (`server.py` `_turn` ~5860–5871, tool images ~5898–5901). Batched generate does not hold that fifo for the whole decode. Vision is a second process on `cuda_device` 0. Encode can run while the other slot decodes, which is good for overlap and bad for GPU0 contention. Display is on GPU1, so GPU0 is the right vision card today.

**Where.** `contrib/reb-dual3090/dual-q6-1m-vision.json` `vision.cuda_device`. `docs/BUILD_AND_RUN.md` vision notes. Measured GPU encode 2.5 s vs CPU 39.7 s (already landed).

**Expected effect.** Image-turn TTFT vs concurrent decode tok/s. `vision.max_tokens` 4096 is the quality/speed knob (1024 is faster, less detail).

**Risk.** Lowering `max_tokens` changes vision quality.

**Effort.** Low to A/B `max_tokens`. Overlap policy is medium.

**VRAM.** GPU vision already occupies ~1.2–1.5 GB on GPU0.

**Draft patch.** None.

#### P1.9 MTP adaptive chain uses lab constants from a Q4 run

**What.** `Session::generate` picks chain length 1..K from acceptance and `ROUND_MS=11.2`, `DRAFT_ROW_MS=1.3`, `DRAFT_CALL_MS=0.65` (comment: Q4, 2026-10-25). Live Q6 dual-3090 round time is higher (~9–14 ms depending on context in older tables; short decode ~400 tok/s with drafts). `--spec 4` plus adapt is already the live setting. `--spec 6/8` was rejected. Lookup drafts (`--lookup` default 15) help copy-like code.

**Where.** `session.cpp` ~445–459, ~640–650. `sfnx.cpp` defaults `K=6` but configs pass `--spec 4`. `FNX_DRAFT_ADAPT` default 1.

**Expected effect.** Coding vs prose decode. Retuning constants to measured Q6 round times might recover a little accept-rate efficiency. `FNX_DRAFT_ADAPT=0` is a diagnostic, not a win.

**Risk.** Greedy output should stay identical (verify still checks drafts). Speed only.

**Effort.** Medium (needs live round timings from the engine log `ms a round`).

**VRAM.** Unchanged.

**Draft patch.** None.

#### P1.10 Prefill HC split default mode 2 changes last bits

**What.** `FNX_PF_HCSPLIT` defaults to 2 on NVIDIA two-card overlap. Mode 1 is bit-identical to the unsplit read; mode 2 “results differ in the last bits”. Live runs already use the default unless the env is set.

**Where.** `prefill.cu` ~1091–1093, log line ~1156–1159.

**Expected effect.** Prefill overlap. Already on. Mode 1 is the equality baseline.

**Risk.** Mode 2 is an existing output-affecting default. Do not treat it as a new win.

**Effort.** None.

**Draft patch.** None.

#### P1.11 Build: PF_JOB 128, LTO/PGO, clang-cl

**What.** Split CUDA flags already include `--use_fast_math`, arch `86-real`, Release. `STRATA_SPLIT_PF_JOB` is 64; 128 dequantizes an expert tile once for twice the tokens (comment in `kernels.hpp`). Host MSVC Release uses `/O2` via CMake. No LTO/PGO in `build_split.bat`. clang-cl is untested here.

**Where.** `contrib/reb-dual3090/build_split.bat`. `engine/src/split/CMakeLists.txt` ~148. `kernels.hpp` ~25–30.

**Expected effect.** Prefill MoE. PF_JOB 128 may raise shared memory / registers. Host flags matter little next to GPU kernels.

**Risk.** PF_JOB 128 needs greedy equality. Fast-math is already on.

**Effort.** Rebuild.

**VRAM.** Watch occupancy / workspace.

**Draft patch.** None.

#### P1.12 `k_idx_score_tc` grid spans `max_pools = max_ctx/4` even when the prompt is short

**What.** Prefill QSA score launches a grid over the full 1M pool width. Blocks with `j0 >= nv_max` return immediately (`qsa.cuh` ~167–168), so the waste is launch/grid overhead, not full memory traffic. Decode uses the rows kernel over visible pools.

**Where.** `kernels.cu` `qsa_select` ~1323–1334. `qsa.cuh` `k_idx_score_tc` ~162–168.

**Expected effect.** Short and medium prefill. Small compared with MoE/GEMM.

**Risk.** Tightening the grid to `nv_max` should be bit-exact.

**Effort.** Low–medium.

**VRAM.** Unchanged.

**Draft patch.** None.

#### P1.13 Conversation-cache size 16384 vs 10240

**What.** 1M configs park up to 16 GiB of host states. 512K configs use 10 GiB. 64 GB RAM also holds ~20.8 GiB word tables. A 450K restore was 1.96 s after the room-before-park fix.

**Where.** `dual-q6-1m-vision.json` args. `session.cpp` park/restore.

**Expected effect.** Multi-conversation Hermes switches. Too small a cache re-reads long chats. Too large a cache pages host RAM (the old 6.5 s park).

**Risk.** No GPU output change.

**Effort.** Low. Confirm live JSON first.

**VRAM.** Unchanged (host RAM).

**Draft patch.** None.

---

### P2 — speculative / crazy (label clearly; do not land without equality tests)

#### P2.1 Texture / sampler path for KV or QSA pooled keys

Ampere texture units are idle in this engine. Binding int8 K/V or f16 pooled QSA keys as textures could help gather latency. CUDA texture objects need extra allocations or careful aliasing. **Speculative. VRAM risk. Bit-exact unlikely** (filtering/rounding). Do not raise VRAM.

#### P2.2 Persistent decode kernel / fused layer

One graph already covers a decode window. A persistent kernel that walks all 40 layers would cut launch overhead further. Huge rewrite. WDDM launch overhead on Windows is real; graphs already address most of it for decode.

#### P2.3 GPU-resident token embedding

Host Q8_0 embed is simple and keeps VRAM free. A GPU embed table costs vocab×N Q8_0 (~0.5 GB class). **Raises VRAM.** Skip while the 200 MB floor is tight.

#### P2.4 DFlash2 instead of MTP

Split DFlash2 exists upstream; this build sets `STRATA_SPLIT_DF2=OFF`. Docs say DFlash2 is faster on greedy code/JSON and slower on sampled text. Live MTP accept is ~0.50. **Output path differs. VRAM ~0.7 GB.** Not a drop-in.

#### P2.5 Port qwen4-opt / main-engine sm_86 kernels into the split engine

`0d42d69f1` changes the **main** engine (`engine/src/kernels/cuda/*`, `engine/src/core/mtp.cpp`), single-card Qwen4. It does not patch `engine/src/split`. Dual3090’s Q6_K MMA tiles and QSA v2 live only in the split tree. `origin/main` is *behind* this fork on those split files (main deleted `qsa_select_test.cu` and the Q6 MMA specializations). Main’s `STRATA_RTX30_*` work is the main engine, Q4-lite, expert RAM, Green Context. Porting it here would fight the “every expert in VRAM” dual-3090 design.

qwen4-opt’s 319 tok/s is UD-IQ4_XS on **one** 3090 at ≤262K. Not comparable to Q6_K split at 1M.

#### P2.6 `FNX_PF_F16ACC=1`, `FNX_PF_MOE_Q8=1`, TF32 router sgemm

Faster accumulation / different expert arithmetic. **Output change.** Same class as the rejected int8 prefill attention. Opt-in lab only.

#### P2.7 `FNX_PF_HCSPLIT_F16=1`

Halves HC-split exchange bytes. Last bits change. Prefill bandwidth on PCIe 4.0 x8 host bounce.

#### P2.8 CUDA graphs for long prefill chunks

Prefill already overlaps ring copies (`FNX_PF_OVERLAP`, default on) and uses copy engines. Capturing 2048-row chunks is painful (cuBLAS, variable T). Speculative TTFT win for medium prompts.

#### P2.9 Vectorized / tensor-core Q6_K decode dots

Decode Q6_K uses `vec_dot_q6_K_q8_1` with `VDR_Q6_K=1` and `__dp4a`. Tensor cores are busy in prefill MMA, not in decode GEMV. A decode MMA path for T=1 is usually a loss. Half-rate FP16 unlock helps `__half2` dequant in prefill MMA (`moe_mma.cuh` Q6_K `put` uses `__hfma2`); tensor-core HMMA is full-rate on GA102 either way. **Unlock-sensitive:** Q6_K prefill dequant CUDA-core half math.

#### P2.10 cp.async on decode attention / Q6 loads

Prefill GDN TC and the rejected int8 attention kernel already use `cp.async`. Decode `k_attn_part` does not. Speculative, bit-exact possible.

#### P2.11 Windows large pages / process priority

`terminal/tools/windows/enable_large_pages.ps1` exists. Host embed/PLE benefit if pages stay locked. OS privilege, not a kernel change.

#### P2.12 Keep the main chat on solo while a short side request waits

Would preserve solo MTP speed (P0.1) at the cost of side-request latency. Policy choice for Hermes. Needs product agreement.

#### P2.13 Start every request in a batch slot

Avoids solo STOP/promote. Solo is documented faster. A/B before changing.

#### P2.14 `FNX_PF_PASS=2` to free pass buffers

Default pass is 4 when HC split is wanted. Pass 2 saves the extra `Rk`/`mixedk` slabs (order 100+ MiB at 2048 rows; more at 4096). Comment: pass 2 gave no overlap gain. Possible VRAM trade for 4096 rows. Prefill may slow.

#### P2.15 Decode ring fp32 (`FNX_RING_F32=1`)

Already known ~30% slower. Accuracy only.

---

## Dec 16 leftovers — verdict

| Leftover | Verdict |
|---|---|
| reasoning-effort server patches on the owner box | Not in this GitHub tree. In-tree behaviour: config/request `medium` is accepted and the dual template rewrites it to `high`. Loop recovery `wrap` is landed. No evidence the server rejects `medium`. The performance issue is thinking length, not a crash. |
| Second-request slot beyond `--batch 2` | `--batch 2` and `pick_slot` prefix matching exist. `SIDE_REQUEST_MIN=2048` protects large held chats when choosing a slot. The remaining hole is **solo → STOP → batch promote** when a second request arrives (P0.1). Engine admit already runs `decode_step` between prefill chunks. |
| Smaller prefill buffer so 4096 rows fit | Score buffer is 256 MiB/card at default `qsa_pf_rows=256` (P0.3). Lowering `FNX_PF_QSA_ROWS` frees VRAM. 4096 rows still needs a live `FNX_PF_TIMING` + nvidia-smi check. Do not raise rows until ≥200 MB free after vision. |
| Upstream qwen4-opt / sm_86 | qwen4-opt is the main engine, one card. Dual3090 already has its own Q6 split port plus later QSA/1M/short-prompt work. Main’s RTX 30 series does not replace this split engine. |

---

## Undocumented or easy-to-miss knobs (this hardware)

Already in the live JSON: `FNX_MTP_EXPERTS=q4_0`, `FNX_ARENA=0`, `FNX_EXPERT_RAM_GIB=off`, `FNX_PF_ROWS=2048`.

Worth an A/B, defaults in parentheses:

| Knob | Default | Notes |
|---|---|---|
| `FNX_PRECAP` | 0 on NVIDIA | P1.1 |
| `FNX_BATCH_DRAFT` | 0 on NVIDIA | P1.2 |
| `FNX_SHORT_PF_MAX` | 128 | P1.3 |
| `FNX_CKPT_MIN` | 256 | already landed |
| `FNX_PF_QSA_ROWS` | 256 | P0.3; multiple of 16 |
| `FNX_PF_TIMING` | off | required for honest A/B |
| `FNX_PF_PASS` | 4 with HC split | P2.14 |
| `FNX_PF_HCSPLIT` | 2 | last bits; 1 = identical |
| `FNX_PF_HCSPLIT_F16` | 0 | P2.7 |
| `FNX_PF_F16ACC` | 0 | output change |
| `FNX_PFX_GDN_TC` | on for non-IQ | leave on |
| `FNX_PFX_ATTN_DMA` | 1 | leave on |
| `FNX_PF_OVERLAP` | 1 | leave on |
| `FNX_DRAFT_ADAPT` | 1 | leave on |
| `FNX_BATCH_DRAFTS` | mtp | `0` disables batch drafts |
| `FNX_ADMIT_INTERLEAVE` | 0 | no gain on 4× R9700; untested here |
| `STRATA_ADMIT_SHORT_FIRST` | 0 | P0.4 |
| `FNX_QSA_V1` | off | fallback; slower at long context |
| `FNX_KV8` | 1 | 0 will not fit 1M |
| `FNX_RING_F32` | 0 | ~30% slower decode |

Leave unset: `FNX_ONEHOP=2`, `FNX_PFX_ATTN_I8=1`, `FNX_QSA_DENSE=1`.

---

## What this review did not find

- No leftover `FNX_QSA_V1` path in the default decode kernels.
- No second copy of the rejected int8 prefill attention on the Q6 default (`attn_i8` stays off unless the env forces it).
- No NVLink/P2P opportunity on these GeForce cards.
- No missing `--batch 2` wiring: configs already pass it.
- Prefill dense path already uses cuBLAS tensor cores; GDN tensor-core scan is already default for Q6.
- Decode graphs for T=1..16 are already warmed at start.

---

## How to A/B on the dual-3090

PowerShell 5.1. No secrets. Run on the live box only. Do not change clocks, power, fans, or firmware. Keep `FNX_PF_ROWS=2048` unless a VRAM experiment says otherwise. After every restart, confirm nvidia-smi **memory.free ≥ 200 MB** on each card once vision is up.

Helper: `contrib/reb-dual3090/abtest-perf.ps1` (prints the matrix and can POST a greedy prompt). Existing client: `contrib/reb-dual3090/strata_bench.py`.

### Setup

```powershell
$root = if ($env:STRATA_ROOT) { $env:STRATA_ROOT } else { 'C:\strata' }
# Stop, edit a COPY of the run config, start. Never edit the only copy without a backup.
Copy-Item "$root\runs\dual-q6-1m-vision.json" "$root\runs\dual-q6-1m-vision.json.bak"
```

Add env keys under `"env"` in the copy, or set process env before start if the launcher forwards them. The JSON `"env"` block is what the engine sees.

Restart:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File "$root\launch\Stop-StrataDual.ps1"
powershell -NoProfile -ExecutionPolicy Bypass -File "$root\launch\Start-StrataDual-1M.ps1"
nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv
```

### Equality gate (every candidate)

Greedy, temperature 0, same prompt, thinking off for kernel tests:

```powershell
$body = '{"model":"qwen4-35b-a3b-q6kxl-dual3090-1m","messages":[{"role":"user","content":"List the first 12 Fibonacci numbers, comma separated."}],"max_tokens":64,"temperature":0,"reasoning_effort":"none"}'
(Invoke-RestMethod http://127.0.0.1:8090/v1/chat/completions -Method Post -ContentType 'application/json' -Body $body).choices[0].message.content
```

Compare full `content` (and `reasoning_content` when thinking is on) to the baseline string. Any kernel/env that claims bit-exact must match.

### Cases

| Id | Change | Watch | Pass rule |
|---|---|---|---|
| H | Idle main chat, fire a short second request (`Say OK` / approval-style) | Main stream stall, log `STOP`/`BGEN`, reused count | Record hitch ms; no kernel claim |
| R | `"reasoning_effort": "low"` vs `"medium"` | Thinking tokens, wall time, quality.py | Quality must hold |
| Q | `FNX_PF_QSA_ROWS=128` | Prefill tok/s, VRAM free, greedy equality | ≥200 MB free; greedy match |
| Q4k | `FNX_PF_ROWS=4096` only if Q frees enough VRAM | Startup OOM, VRAM free | Abort if free < 200 MB |
| G | `FNX_PRECAP=1`, then add `FNX_BATCH_DRAFT=1` | Two concurrent streams, VRAM, greedy | Greedy match; VRAM floor |
| S | `FNX_SHORT_PF_MAX=256` | TTFT at 160–255 token prompts | Greedy match vs baseline path |
| A | `STRATA_ADMIT_SHORT_FIRST=256` | Side-request TTFT during a long prefill | No output change |
| L | Confirm PLE/embed `locked` in the engine log | Prefill tok/s | If not locked, fix RAM pressure first |
| C | `--conversation-cache-mib` 10240 vs 16384 | Host RAM, 450K switch time | No paging |

### Timing sources

- Engine log: `prompt N tokens = R reused + M read in X ms, G generated in Y ms (Z tok/s)`
- `FNX_PF_TIMING=1`: `session read: ... setup= prefill= ckpt=` and `prefill buffers on card`
- Short TTFT: streaming client, back-to-back and 4 s spaced (P8)
- nvidia-smi free memory after vision is up

### Do not A/B as wins

`FNX_ONEHOP=2`, `--spec 6/8`, `FNX_PFX_ATTN_I8=1`, NVLink, `FNX_KV8=0` at 1M, `FNX_PF_ROWS>2048` without a VRAM proof.

---

## Draft patches in this review branch

- This report
- `contrib/reb-dual3090/abtest-perf.ps1` — A/B helper
- Pointer from `contrib/reb-dual3090/README.md`

No engine default was changed. No live-machine benchmark is claimed.
