// QSA: the attention layers' block selection (included by kernels.cu), as llama.cpp's qwen4exp graph builds it.
// Blocks of QSA_POOL positions in order; a block's key is the mean of its members' raw indexer keys, RMS-normed and
// rotated to its first member's position, kept in f16 (the cache type). A row at position p sees the complete
// blocks [0, (p + 1) / 4) and always attends its tail, the last (p + 1) % 4 positions; it scores the visible blocks
// with its indexer query (4 heads, each RMS-normed and rotated to p): sum over heads of relu(q_h . k) / sqrt(128),
// and keeps the QSA_TOP highest (the lower block on a tie; llama.cpp's CUDA top-k takes tied blocks in atomic order,
// so any choice among exact ties is one it can make). With QSA_TOP or fewer visible blocks every block is kept: the
// attention is dense. Every card computes the same selection from the same inputs.
namespace {

constexpr int QSA_POOL = 4, QSA_TOP = QSA_TOP_K / QSA_POOL, QSA_DIM = QSA_KEY, QSA_ROT = NROT;
static_assert(QSA_DIM % 16 == 0 && QSA_ROT <= QSA_DIM && QSA_TOP_K % QSA_POOL == 0,
              "the score tiles take QSA_DIM in sixteens, the rotary must fit a key, and top_k must divide into whole pools");
constexpr int QSA_ROWS = QSA_HEADS * QSA_DIM + QSA_DIM;   // the projection's rows: q (QSA_HEADS heads), then k

constexpr int QSA_MAXSEL = QSA_TOP * QSA_POOL + QSA_POOL - 1;

__device__ __forceinline__ float bf16f(uint16_t h) { return __uint_as_float((unsigned) h << 16); }

// y[t][r] = W_r . x[t] for the QSA_ROWS rows (r < QSA_HEADS * QSA_DIM: wq row r, else wk row r - that many), bf16 weights,
// f32 activations; a warp per row
template <int T>
__global__ void __launch_bounds__(256) k_idx_proj(const uint16_t* __restrict__ wq, const uint16_t* __restrict__ wk,
                                                 const float* __restrict__ x, float* __restrict__ y) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r = blockIdx.x * 8 + warp;
    if (r >= QSA_ROWS) return;
    const uint16_t* w = r < QSA_HEADS * QSA_DIM ? wq + (size_t) r * N : wk + (size_t) (r - QSA_HEADS * QSA_DIM) * N;
    float acc[T] = {};
#pragma unroll 4
    for (int c = lane * 2; c < N; c += 64) {
        const unsigned wv = *reinterpret_cast<const unsigned*>(w + c);
        const float w0 = bf16f((uint16_t) (wv & 0xffffu)), w1 = bf16f((uint16_t) (wv >> 16));
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float2 xv = *reinterpret_cast<const float2*>(x + (size_t) t * N + c);
            acc[t] = fmaf(w0, xv.x, fmaf(w1, xv.y, acc[t]));
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float v = wsum(acc[t]);
        if (lane == 0) y[(size_t) t * QSA_ROWS + r] = v;
    }
}

// x (QSA_DIM values, one per thread): RMS norm with w, then NEOX rotary on the first QSA_ROT dims at pos
__device__ __forceinline__ float idx_norm_rope(float v, const float* w, int pos, float eps, const Rope& base, float* sh, float* buf) {
    const int i = threadIdx.x;
    const float ms = block_sum(v * v, sh) / (float) QSA_DIM;
    const float y = v * rsqrtf(ms + eps) * w[i];
    buf[i] = y;
    __syncthreads();
    float out = y;
    if (i < QSA_ROT) {
        const int k = i % (QSA_ROT / 2);
        const float theta = (float) rope_pos(base, pos, k) * rope_unit_freq(base, k, QSA_ROT);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        sn *= base.mscale; cs *= base.mscale;
        const float x0 = buf[k], x1 = buf[k + QSA_ROT / 2];
        out = i < QSA_ROT / 2 ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
    }
    __syncthreads();
    return out;
}

// block (row t, part): part < 4: indexer query head `part` normed and rotated into q; part 4: the raw key into the ring
__global__ void __launch_bounds__(QSA_DIM) k_idx_prep(const float* __restrict__ y, const float* __restrict__ qn, __half* ring, int ring_rows,
                                                      float* __restrict__ q, const int* pos0p, float eps, Rope base) {
    const int t = blockIdx.x, part = blockIdx.y, i = threadIdx.x, p = *pos0p + t;
    __shared__ float sh[32];
    __shared__ float buf[QSA_DIM];
    const float* yt = y + (size_t) t * QSA_ROWS;
    if (part < QSA_HEADS) {
        q[(size_t) t * QSA_HEADS * QSA_DIM + part * QSA_DIM + i] =
            idx_norm_rope(yt[part * QSA_DIM + i], qn, p, eps, base, sh, buf);
    } else {
        ring[(size_t) (p % ring_rows) * QSA_DIM + i] = __float2half_rn(yt[QSA_HEADS * QSA_DIM + i]);
    }
}

// a row whose position completes a block pools it: the mean of the members' raw keys (f16), normed, rotated to the
// first member, stored f16
__global__ void __launch_bounds__(QSA_DIM) k_idx_pool(const __half* ring, int ring_rows, const float* __restrict__ kn, __half* pooled, KvPages g,
                                                      const int* pos0p, float eps, Rope base) {
    const int t = blockIdx.x, i = threadIdx.x, p = *pos0p + t;
    if ((p + 1) % QSA_POOL != 0) return;
    __shared__ float sh[32];
    __shared__ float buf[QSA_DIM];
    float v = 0.f;
#pragma unroll
    for (int m = 0; m < QSA_POOL; ++m) v += __half2float(ring[(size_t) ((p - (QSA_POOL - 1) + m) % ring_rows) * QSA_DIM + i]);
    v *= 1.0f / (float) QSA_POOL;
    const int j = (p + 1) / QSA_POOL - 1;
    pooled[kvp_block(g, j) + i] = __float2half_rn(idx_norm_rope(v, kn, p - (QSA_POOL - 1), eps, base, sh, buf));
}

// k_idx_prep and k_idx_pool in one launch: parts 0 .. QSA_HEADS as k_idx_prep's, part QSA_HEADS + 1 k_idx_pool's, which
// takes the window's own raw keys from y (rounded to f16 as the ring holds them) and the earlier ones from the ring
__global__ void __launch_bounds__(QSA_DIM) k_idx_prep_pool(const float* __restrict__ y, const float* __restrict__ qn,
                                                           const float* __restrict__ kn, __half* ring, int ring_rows, float* __restrict__ q,
                                                           __half* pooled, KvPages g, const int* pos0p, float eps, Rope base) {
    const int t = blockIdx.x, part = blockIdx.y, i = threadIdx.x, pos0 = *pos0p, p = pos0 + t;
    __shared__ float sh[32];
    __shared__ float buf[QSA_DIM];
    const float* yt = y + (size_t) t * QSA_ROWS;
    if (part < QSA_HEADS) {
        q[(size_t) t * QSA_HEADS * QSA_DIM + part * QSA_DIM + i] = idx_norm_rope(yt[part * QSA_DIM + i], qn, p, eps, base, sh, buf);
    } else if (part == QSA_HEADS) {
        ring[(size_t) (p % ring_rows) * QSA_DIM + i] = __float2half_rn(yt[QSA_HEADS * QSA_DIM + i]);
    } else {
        if ((p + 1) % QSA_POOL != 0) return;
        float v = 0.f;
#pragma unroll
        for (int m = 0; m < QSA_POOL; ++m) {
            const int pm = p - (QSA_POOL - 1) + m;
            v += __half2float(pm >= pos0 ? __float2half_rn(y[(size_t) (pm - pos0) * QSA_ROWS + QSA_HEADS * QSA_DIM + i])
                                         : ring[(size_t) (pm % ring_rows) * QSA_DIM + i]);
        }
        v *= 1.0f / (float) QSA_POOL;
        const int j = (p + 1) / QSA_POOL - 1;
        pooled[kvp_block(g, j) + i] = __float2half_rn(idx_norm_rope(v, kn, p - (QSA_POOL - 1), eps, base, sh, buf));
    }
}

// scores[t][j] for the visible blocks j of rows with more than QSA_TOP of them: a thread per block
__global__ void __launch_bounds__(256) k_idx_score(const float* __restrict__ q, const __half* __restrict__ pooled, KvPages g,
                                                   float* __restrict__ scores, int max_pools, const int* pos0p, LaneRows lr) {
    const int t = blockIdx.y, p = row_pos(lr, pos0p, t), nv = (p + 1) / QSA_POOL;
    if (nv <= QSA_TOP) return;
    g = row_pages(g, lr, t);
    __shared__ float qs[QSA_HEADS * QSA_DIM];
    for (int k = threadIdx.x; k < QSA_HEADS * QSA_DIM; k += blockDim.x) qs[k] = q[(size_t) t * QSA_HEADS * QSA_DIM + k];
    __syncthreads();
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= nv) return;
    const uint4* kr = reinterpret_cast<const uint4*>(pooled + kvp_block(g, j));
    float d[QSA_HEADS] = {};
#pragma unroll 4
    for (int c = 0; c < QSA_DIM / 8; ++c) {
        const uint4 u = kr[c];
        const __half2* h2 = reinterpret_cast<const __half2*>(&u);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 kv = __half22float2(h2[k]);
            const int dim = c * 8 + 2 * k;
#pragma unroll
            for (int h = 0; h < QSA_HEADS; ++h) d[h] = fmaf(qs[h * QSA_DIM + dim], kv.x, fmaf(qs[h * QSA_DIM + dim + 1], kv.y, d[h]));
        }
    }
    const float w = rsqrtf((float) QSA_DIM);
    float s = 0.f;
#pragma unroll
    for (int h = 0; h < QSA_HEADS; ++h) s += fmaxf(d[h], 0.f) * w;
    scores[(size_t) t * max_pools + j] = s;
}

// the same for a prompt's rows on the tensor cores: a block takes 16 rows (their 4 heads: 64 rows of q, in f16 high and
// low halves) against 64 blocks' keys (f16 already), f32 accumulation; each key is read once per 16 rows instead of once
// per row. Columns past a row's visible blocks get scores too (the select reads only the visible ones)
constexpr int QSC_ROWS = 16, QSC_KEYS = 64, QSC_LD = QSA_DIM + 8, QSC_SLD = 16 + 4;
__global__ void __launch_bounds__(256) k_idx_score_tc(const float* __restrict__ q, const __half* __restrict__ pooled, KvPages g,
                                                      float* __restrict__ scores, int max_pools, const int* pos0p, int T) {
    using namespace nvcuda;
    const int t0 = blockIdx.y * QSC_ROWS, j0 = blockIdx.x * QSC_KEYS, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int tl = min(T, t0 + QSC_ROWS) - 1;   // the block's last row sees the most blocks
    const int nv_max = (*pos0p + tl + 1) / QSA_POOL;
    if (nv_max <= QSA_TOP || j0 >= nv_max) return;
    __shared__ __align__(32) __half qh[QSC_ROWS * QSA_HEADS][QSC_LD];
    __shared__ __align__(32) __half ql[QSC_ROWS * QSA_HEADS][QSC_LD];
    __shared__ __align__(32) float st[8][16][QSC_SLD];
    for (int e = tid; e < QSC_ROWS * QSA_HEADS * QSA_DIM; e += 256) {
        const int r = e / QSA_DIM, d = e % QSA_DIM;
        const float x = t0 + r / QSA_HEADS < T ? q[(size_t) t0 * QSA_HEADS * QSA_DIM + e] : 0.f;
        const __half h = __float2half_rn(x);
        qh[r][d] = h;
        ql[r][d] = __float2half_rn(x - __half2float(h));
    }
    __syncthreads();
    const float w = rsqrtf((float) QSA_DIM);
    // 16 output tiles (4 of rows x 4 of keys); warp w takes row tile w / 2, key tiles 2 (w % 2) and 2 (w % 2) + 1
    const int rt = warp / 2;
    for (int kk = 0; kk < 2; ++kk) {
        const int kt = (warp % 2) * 2 + kk, jt = j0 + kt * 16;
        if (jt >= nv_max) break;
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> fs;
        wmma::fill_fragment(fs, 0.f);
#pragma unroll
        for (int d0 = 0; d0 < QSA_DIM; d0 += 16) {
            wmma::load_matrix_sync(fb, pooled + kvp_block(g, jt) + d0, QSA_DIM);   // 16 blocks never cross a page (48)
            wmma::load_matrix_sync(fa, &qh[rt * 16][d0], QSC_LD);
            wmma::mma_sync(fs, fa, fb, fs);
            wmma::load_matrix_sync(fa, &ql[rt * 16][d0], QSC_LD);
            wmma::mma_sync(fs, fa, fb, fs);
        }
        wmma::store_matrix_sync(&st[warp][0][0], fs, QSC_SLD, wmma::mem_row_major);
        __syncwarp();
        // the tile's 4 rows x 16 keys: the heads' relus summed in k_idx_score's order
        for (int e = lane; e < 4 * 16; e += 32) {
            const int r = e / 16, c = e % 16, t = t0 + rt * 4 + r, j = jt + c;
            if (t >= T || j >= max_pools) continue;
            float s = 0.f;
#pragma unroll
            for (int h = 0; h < QSA_HEADS; ++h) s += fmaxf(st[warp][r * QSA_HEADS + h][c], 0.f) * w;
            scores[(size_t) t * max_pools + j] = s;
        }
        __syncwarp();
    }
}

// hs = 0: this card owns block j when kv_card(j) == card, and cells are local indices.
// hs = 1 (FNX_KV_HEADSPLIT): every card keeps every selected block, and cells are global positions j * 4 + m, so both
// cards attend the same list. The radix select and the tie rule are the same either way.
__device__ __forceinline__ bool qsa_owns(int j, int card, int hs) { return hs || kv_card(j) == card; }
__device__ __forceinline__ int qsa_cell(int j, int m, int hs) {
    return hs ? j * QSA_POOL + m : kv_local_block(j) * QSA_POOL + m;
}

// row t's attended positions on this card (block j owned by card kv_card(j)), as local indices kv_local_block(j) * 4 + p % 4, ascending,
// into cells[t] (n_cells[t] of them), or n_cells[t] = -1 when every visible block is kept (dense). A block per row: a radix select of the QSA_TOP-th highest score (scores >= 0: their bits
// order as unsigned), then the blocks above it and the first ties by index, in index order, then the tail.
constexpr int QSA_SEL_THREADS = 1024;
__global__ void __launch_bounds__(QSA_SEL_THREADS) k_idx_select(const float* __restrict__ scores, int* __restrict__ cells,
                                                                int* __restrict__ n_cells, int max_pools, const int* pos0p,
                                                                int card, LaneRows lr, int hs = 0) {
    const int t = blockIdx.x, tid = threadIdx.x, p = row_pos(lr, pos0p, t), nv = (p + 1) / QSA_POOL, n_tail = (p + 1) % QSA_POOL;
    if (nv <= QSA_TOP) {
        if (tid == 0) n_cells[t] = -1;
        return;
    }
    const unsigned* key = reinterpret_cast<const unsigned*>(scores + (size_t) t * max_pools);
    __shared__ unsigned hist[256];
    __shared__ unsigned prefix_s, want_s;
    unsigned prefix = 0, mask = 0, want = QSA_TOP;   // find the want-th largest among keys matching prefix on mask
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = tid; b < 256; b += QSA_SEL_THREADS) hist[b] = 0;
        __syncthreads();
        // a warp's keys of one bin counted with one atomic (scores share their high bits: per key, the first pass's
        // atomics all hit two or three bins and queue)
        for (int j0 = 0; j0 < nv; j0 += QSA_SEL_THREADS) {
            const int j = j0 + tid;
            const unsigned k = j < nv ? key[j] : 0u;
            const bool in = j < nv && (k & mask) == prefix;
            const unsigned bin = in ? (k >> shift) & 255u : 256u;
#if FNX_HIP
            const unsigned peers = (unsigned) __match_any_sync(0xffffffffull, bin);   // HIP wants a 64-bit mask (wave32: the high half is empty)
#else
            const unsigned peers = __match_any_sync(0xffffffffu, bin);
#endif
            if (in && (tid & 31) == __ffs(peers) - 1) atomicAdd(&hist[bin], (unsigned) __popc(peers));
        }
        __syncthreads();
        if (tid < 32) {   // the highest bin b > 0 where the count from 255 down reaches want, else 0; acc: the count above b
            const int lane = tid, hi = 255 - 8 * lane;   // lane l: bins hi .. hi - 7
            unsigned own = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) own += hist[hi - i];
            unsigned before = own;   // inclusive scan over the lanes (higher bins first), then exclusive
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned v = __shfl_up_sync(0xffffffffu, before, o);
                if (lane >= o) before += v;
            }
            before -= own;
            const unsigned hit = __ballot_sync(0xffffffffu, before + own >= want);
            const int first = hit ? __ffs(hit) - 1 : 31;
            if (lane == first) {
                unsigned acc = before;
                int b = hi - 7;
                for (int i = 0; i < 8; ++i) {
                    const int bb = hi - i;
                    if (bb == 0 || acc + hist[bb] >= want) {
                        b = bb;
                        break;
                    }
                    acc += hist[bb];
                }
                prefix_s = prefix | ((unsigned) b << shift);
                want_s = want - acc;
            }
        }
        __syncthreads();
        prefix = prefix_s;
        want = want_s;
        mask |= 255u << shift;
        __syncthreads();
    }
    // prefix: the threshold key; `want` ties at it are kept (the first by index). Contiguous chunks per thread
    const unsigned thr = prefix;
    const int chunk = (nv + QSA_SEL_THREADS - 1) / QSA_SEL_THREADS, j0 = min(nv, tid * chunk), j1 = min(nv, j0 + chunk);
    int n_gt = 0, n_eq = 0;
    for (int j = j0; j < j1; ++j) {
        const unsigned k = key[j];
        n_gt += k > thr;
        n_eq += k == thr;
    }
    __shared__ int s_gt[QSA_SEL_THREADS], s_eq[QSA_SEL_THREADS];
    s_gt[tid] = n_gt;
    s_eq[tid] = n_eq;
    __syncthreads();
    // exclusive scans (Hillis-Steele over the block)
    for (int o = 1; o < QSA_SEL_THREADS; o <<= 1) {
        const int a = tid >= o ? s_gt[tid - o] : 0, e = tid >= o ? s_eq[tid - o] : 0;
        __syncthreads();
        s_gt[tid] += a;
        s_eq[tid] += e;
        __syncthreads();
    }
    // which blocks of the chunk are taken (ties: the first `want` by index), then how many of them this card owns
    const int eq_start = s_eq[tid] - n_eq;
    int own = 0;
    {
        int eq_before = eq_start;
        for (int j = j0; j < j1; ++j) {
            const unsigned k = key[j];
            bool take = k > thr;
            if (k == thr) take = eq_before++ < (int) want;
            own += take && qsa_owns(j, card, hs);
        }
    }
    __syncthreads();
    s_gt[tid] = own;
    __syncthreads();
    for (int o = 1; o < QSA_SEL_THREADS; o <<= 1) {
        const int a = tid >= o ? s_gt[tid - o] : 0;
        __syncthreads();
        s_gt[tid] += a;
        __syncthreads();
    }
    int out = s_gt[tid] - own;   // owned selected blocks before this chunk
    int* row = cells + (size_t) t * QSA_MAXSEL;
    {
        int eq_before = eq_start;
        for (int j = j0; j < j1; ++j) {
            const unsigned k = key[j];
            bool take = k > thr;
            if (k == thr) take = eq_before++ < (int) want;
            if (take && qsa_owns(j, card, hs)) {
#pragma unroll
                for (int m = 0; m < QSA_POOL; ++m) row[out * QSA_POOL + m] = qsa_cell(j, m, hs);
                ++out;
            }
        }
    }
    if (tid == QSA_SEL_THREADS - 1) {   // the last chunk's thread: `out` is the card's selected-block count
        int n = out * QSA_POOL;
        const int jt = p / QSA_POOL;   // the tail's block (incomplete)
        if (qsa_owns(jt, card, hs))
            for (int m = 0; m < n_tail; ++m) row[n++] = qsa_cell(jt, (p - n_tail + 1 + m) % QSA_POOL, hs);
        n_cells[t] = n;
    }
}


#if !FNX_HIP
// ---- REB review (Dec 16, 2026): the same QSA picks, faster on long contexts ----
// k_idx_score and k_idx_select above are what the engine always ran; FNX_QSA_V1=1 keeps them. These give the same
// scores bit for bit and the same cells in the same order:
//  - k_idx_score_rows: one thread per block for ALL the window's rows. It reads the block's pooled key once (k_idx_score
//    reads it once per row: a verify window of 5 rows read every pooled key 5 times, 64 MiB a layer at 1M) and adds each
//    row's products in k_idx_score's exact order. Rows of other lanes (another page table) read their own key.
//  - k_idx_select_v2: the same radix select and tie rule, but every pass reads the row with 16-byte loads, 4 in flight a
//    thread (k_idx_select had one 4-byte load in flight a thread: a pass over a 1 MiB row of scores took ~0.15 ms, latency
//    bound, on the one SM a row gets), and the final passes go warp by warp over contiguous segments, coalesced, instead
//    of a thread per contiguous chunk. When the ties at the threshold are all taken (the usual case) one pass is skipped.
template <int TMAX>
__global__ void __launch_bounds__(256) k_idx_score_rows(const float* __restrict__ q, const __half* __restrict__ pooled, KvPages g,
                                                        float* __restrict__ scores, int max_pools, const int* pos0p, LaneRows lr, int T) {
    __shared__ float qs[TMAX * QSA_HEADS * QSA_DIM];
    __shared__ int nv_s[TMAX];
    __shared__ int nv_max_s;
    const int tid = threadIdx.x;
    if (tid == 0) nv_max_s = 0;
    __syncthreads();
    if (tid < T) {
        const int nv = (row_pos(lr, pos0p, tid) + 1) / QSA_POOL;
        nv_s[tid] = nv;
        if (nv > QSA_TOP) atomicMax(&nv_max_s, nv);
    }
    __syncthreads();
    const int j0 = blockIdx.x * blockDim.x;
    if (j0 >= nv_max_s) return;   // no row scores this block's keys (rows with QSA_TOP or fewer blocks are dense)
    for (int k = tid; k < T * QSA_HEADS * QSA_DIM; k += blockDim.x)
        if (nv_s[k / (QSA_HEADS * QSA_DIM)] > QSA_TOP) qs[k] = q[k];
    __syncthreads();
    const int j = j0 + tid;
    const float w = rsqrtf((float) QSA_DIM);
    const int* cur = nullptr;
    uint4 kr[QSA_DIM / 8];
    for (int t = 0; t < T; ++t) {
        const int nv = nv_s[t];
        if (nv <= QSA_TOP || j >= nv) continue;
        const KvPages gt = row_pages(g, lr, t);
        if (gt.pt != cur || !cur) {
            const uint4* src = reinterpret_cast<const uint4*>(pooled + kvp_block(gt, j));
#pragma unroll
            for (int c = 0; c < QSA_DIM / 8; ++c) kr[c] = src[c];
            cur = gt.pt;
        }
        const float* qt = qs + t * QSA_HEADS * QSA_DIM;
        float d[QSA_HEADS] = {};
#pragma unroll
        for (int c = 0; c < QSA_DIM / 8; ++c) {
            const uint4 u = kr[c];
            const __half2* h2 = reinterpret_cast<const __half2*>(&u);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 kv = __half22float2(h2[k]);
                const int dim = c * 8 + 2 * k;
#pragma unroll
                for (int h = 0; h < QSA_HEADS; ++h) d[h] = fmaf(qt[h * QSA_DIM + dim], kv.x, fmaf(qt[h * QSA_DIM + dim + 1], kv.y, d[h]));
            }
        }
        float s = 0.f;
#pragma unroll
        for (int h = 0; h < QSA_HEADS; ++h) s += fmaxf(d[h], 0.f) * w;
        scores[(size_t) t * max_pools + j] = s;
    }
}

__device__ __forceinline__ int qsel_wsum(int v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ int qsel_wscan_ex(int v, int lane) {   // exclusive prefix over the warp's lanes
    int inc = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int u = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += u;
    }
    return inc - v;
}
// keys [i, i + 4) of the row: one 16-byte load when they are all inside it (and the row is 16-byte aligned), else one
// by one; keys past nv read as 0 and are marked out (ok bit m: key i + m is in)
__device__ __forceinline__ uint4 qsel_load4(const unsigned* key, int i, int nv, bool vec, unsigned& ok) {
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (vec && i + 3 < nv) {
        v = __ldg(reinterpret_cast<const uint4*>(key + i));
        ok = 15u;
        return v;
    }
    ok = 0u;
    if (i < nv) v.x = __ldg(key + i), ok |= 1u;
    if (i + 1 < nv) v.y = __ldg(key + i + 1), ok |= 2u;
    if (i + 2 < nv) v.z = __ldg(key + i + 2), ok |= 4u;
    if (i + 3 < nv) v.w = __ldg(key + i + 3), ok |= 8u;
    return v;
}
__device__ __forceinline__ unsigned qsel_at(const uint4& v, int m) { return m == 0 ? v.x : m == 1 ? v.y : m == 2 ? v.z : v.w; }

constexpr int QSEL_U = 4;   // 16-byte loads in flight a thread
__global__ void __launch_bounds__(QSA_SEL_THREADS) k_idx_select_v2(const float* __restrict__ scores, int* __restrict__ cells,
                                                                   int* __restrict__ n_cells, int max_pools, const int* pos0p,
                                                                   int card, LaneRows lr, int hs = 0) {
    constexpr int NW = QSA_SEL_THREADS / 32;
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int p = row_pos(lr, pos0p, t), nv = (p + 1) / QSA_POOL, n_tail = (p + 1) % QSA_POOL;
    if (nv <= QSA_TOP) {
        if (tid == 0) n_cells[t] = -1;
        return;
    }
    const unsigned* key = reinterpret_cast<const unsigned*>(scores + (size_t) t * max_pools);
    const bool vec = (reinterpret_cast<size_t>(key) & 15u) == 0;
    __shared__ unsigned hist[256];
    __shared__ unsigned prefix_s, want_s;
    unsigned prefix = 0, mask = 0, want = QSA_TOP;   // find the want-th largest among keys matching prefix on mask
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = tid; b < 256; b += QSA_SEL_THREADS) hist[b] = 0;
        __syncthreads();
        // as k_idx_select: a warp's keys of one bin counted with one atomic
        for (int base = 0; base < nv; base += QSA_SEL_THREADS * 4 * QSEL_U) {
            uint4 v[QSEL_U];
            unsigned ok[QSEL_U];
#pragma unroll
            for (int u = 0; u < QSEL_U; ++u) v[u] = qsel_load4(key, base + (u * QSA_SEL_THREADS + tid) * 4, nv, vec, ok[u]);
#pragma unroll
            for (int u = 0; u < QSEL_U; ++u)
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const unsigned k = qsel_at(v[u], m);
                    const bool in = ((ok[u] >> m) & 1u) && (k & mask) == prefix;
                    const unsigned bin = in ? (k >> shift) & 255u : 256u;
                    const unsigned peers = __match_any_sync(0xffffffffu, bin);
                    if (in && lane == __ffs(peers) - 1) atomicAdd(&hist[bin], (unsigned) __popc(peers));
                }
        }
        __syncthreads();
        if (tid < 32) {   // k_idx_select's pick, unchanged
            const int hi = 255 - 8 * lane;
            unsigned own = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) own += hist[hi - i];
            unsigned before = own;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned v = __shfl_up_sync(0xffffffffu, before, o);
                if (lane >= o) before += v;
            }
            before -= own;
            const unsigned hit = __ballot_sync(0xffffffffu, before + own >= want);
            const int first = hit ? __ffs(hit) - 1 : 31;
            if (lane == first) {
                unsigned acc = before;
                int b = hi - 7;
                for (int i = 0; i < 8; ++i) {
                    const int bb = hi - i;
                    if (bb == 0 || acc + hist[bb] >= want) {
                        b = bb;
                        break;
                    }
                    acc += hist[bb];
                }
                prefix_s = prefix | ((unsigned) b << shift);
                want_s = want - acc;
            }
        }
        __syncthreads();
        prefix = prefix_s;
        want = want_s;
        mask |= 255u << shift;
        __syncthreads();
    }
    const unsigned thr = prefix;
    // the final passes: warp w takes keys [w * seg, (w + 1) * seg), in steps of 32 lanes x 4 keys (index order: step, lane, key)
    const int seg = (((nv + NW - 1) / NW) + 127) & ~127;
    const int w0 = min(nv, warp * seg), w1 = min(nv, w0 + seg);
    constexpr int STEP = 128 * QSEL_U;
    __shared__ int s_eq[NW], s_own[NW], s_tot[2];
    // pass A: per warp, the keys equal to the threshold and the owned keys at or over it
    int n_eq = 0, n_own_ge = 0;
    for (int b0 = w0; b0 < w1; b0 += STEP) {
        uint4 v[QSEL_U];
        unsigned ok[QSEL_U];
#pragma unroll
        for (int u = 0; u < QSEL_U; ++u) v[u] = qsel_load4(key, b0 + u * 128 + lane * 4, w1, vec, ok[u]);
#pragma unroll
        for (int u = 0; u < QSEL_U; ++u)
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (!((ok[u] >> m) & 1u)) continue;
                const unsigned k = qsel_at(v[u], m);
                const int j = b0 + u * 128 + lane * 4 + m;
                n_eq += k == thr;
                n_own_ge += k >= thr && qsa_owns(j, card, hs);
            }
    }
    n_eq = qsel_wsum(n_eq);
    n_own_ge = qsel_wsum(n_own_ge);
    if (lane == 0) s_eq[warp] = n_eq, s_own[warp] = n_own_ge;
    __syncthreads();
    if (warp == 0) {   // exclusive scans over the warps; s_tot[0]: every key at the threshold
        const int e = s_eq[lane], o = s_own[lane];
        const int ee = qsel_wscan_ex(e, lane), oe = qsel_wscan_ex(o, lane);
        s_eq[lane] = ee;
        s_own[lane] = oe;
        if (lane == 31) s_tot[0] = ee + e;
    }
    __syncthreads();
    const bool all_ties = s_tot[0] <= (int) want;   // every key at the threshold is taken: take = key >= thr
    const int eq_start = s_eq[warp];
    if (!all_ties) {
        // pass B (some ties are left out): the owned taken keys per warp, the ties taken first by index
        __syncthreads();
        int own = 0, eq_run = eq_start;
        for (int b0 = w0; b0 < w1; b0 += STEP) {
            uint4 v[QSEL_U];
            unsigned ok[QSEL_U];
#pragma unroll
            for (int u = 0; u < QSEL_U; ++u) v[u] = qsel_load4(key, b0 + u * 128 + lane * 4, w1, vec, ok[u]);
#pragma unroll
            for (int u = 0; u < QSEL_U; ++u) {
                int le = 0;
#pragma unroll
                for (int m = 0; m < 4; ++m) le += ((ok[u] >> m) & 1u) && qsel_at(v[u], m) == thr;
                int eb = eq_run + qsel_wscan_ex(le, lane);
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (!((ok[u] >> m) & 1u)) continue;
                    const unsigned k = qsel_at(v[u], m);
                    const int j = b0 + u * 128 + lane * 4 + m;
                    bool take = k > thr;
                    if (k == thr) take = eb++ < (int) want;
                    own += take && qsa_owns(j, card, hs);
                }
                eq_run += qsel_wsum(le);
            }
        }
        own = qsel_wsum(own);
        __syncthreads();
        if (lane == 0) s_own[warp] = own;
        __syncthreads();
        if (warp == 0) {
            const int o = s_own[lane];
            s_own[lane] = qsel_wscan_ex(o, lane);
        }
        __syncthreads();
    }
    // pass C: the cells, in index order
    int* row = cells + (size_t) t * QSA_MAXSEL;
    int out = s_own[warp], eq_run = eq_start;
    for (int b0 = w0; b0 < w1; b0 += STEP) {
        uint4 v[QSEL_U];
        unsigned ok[QSEL_U];
#pragma unroll
        for (int u = 0; u < QSEL_U; ++u) v[u] = qsel_load4(key, b0 + u * 128 + lane * 4, w1, vec, ok[u]);
#pragma unroll
        for (int u = 0; u < QSEL_U; ++u) {
            unsigned takem = 0u;
            int le = 0;
            if (!all_ties) {
#pragma unroll
                for (int m = 0; m < 4; ++m) le += ((ok[u] >> m) & 1u) && qsel_at(v[u], m) == thr;
            }
            int eb = all_ties ? 0 : eq_run + qsel_wscan_ex(le, lane);
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (!((ok[u] >> m) & 1u)) continue;
                const unsigned k = qsel_at(v[u], m);
                const int j = b0 + u * 128 + lane * 4 + m;
                bool take = all_ties ? k >= thr : k > thr;
                if (!all_ties && k == thr) take = eb++ < (int) want;
                if (take && qsa_owns(j, card, hs)) takem |= 1u << m;
            }
            const int c = __popc(takem);
            int at = out + qsel_wscan_ex(c, lane);
#pragma unroll
            for (int m = 0; m < 4; ++m)
                if ((takem >> m) & 1u) {
                    const int j = b0 + u * 128 + lane * 4 + m;
#pragma unroll
                    for (int r = 0; r < QSA_POOL; ++r) row[at * QSA_POOL + r] = qsa_cell(j, r, hs);
                    ++at;
                }
            out += qsel_wsum(c);
            if (!all_ties) eq_run += qsel_wsum(le);
        }
    }
    if (lane == 0) s_own[warp] = out;   // this warp's end: the last warp's is the card's selected-block count
    __syncthreads();
    if (tid == 0) {
        int n = s_own[NW - 1] * QSA_POOL;
        const int jt = p / QSA_POOL;   // the tail's block (incomplete)
        if (qsa_owns(jt, card, hs))
            for (int m = 0; m < n_tail; ++m) row[n++] = qsa_cell(jt, (p - n_tail + 1 + m) % QSA_POOL, hs);
        n_cells[t] = n;
    }
}
#endif  // !FNX_HIP

}  // namespace
