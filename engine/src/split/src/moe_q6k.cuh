// Expert Q6_K decode for sm_86 (FNX_MOE_SM86=1). Included by kernels.cu after moe_q4k.cuh.
//
// The stock path is k_moe_gu / k_moe_gu_sd / k_moe_down calling vec_dot_q6_K_q8_1 once per (lane, k-block, token).
// Each of those calls re-reads the 210-byte block (ql, qh, scales, d) through 2-byte loads: Q6_K rows are only
// 2-byte aligned, so the generic dot cannot use 16-byte global loads. A warp of 32 lanes also re-reads d 32 times
// and the scales many times. With MTP the verify window is T = 1..16 rows, and a job's n tokens share one expert,
// so the same weight bytes are asked for again on every token.
//
// This variant:
//   * one warp owns one output row (32 lanes, iqs = lane, same as the stock G = 32 launch);
//   * the warp copies the 210-byte block into shared memory as 105 uint16 loads (2-byte aligned, coalesced);
//   * each lane unpacks its Q6_K slice once (vl, vh, two scales, d) and applies vec_dot_q6_K_q8_1's arithmetic
//     to every token of the job, in the same k-block order and the same 32-lane xor-reduction as job_store;
//   * gate|up double-buffers the next k-block's load in a second smem slot while the current slot is dotted.
// Per-output accumulation order is unchanged, so FNX_MOE_SM86=1 is bit-exact with the stock path.
// No persistent device buffers: only a few KB of shared memory per block.
namespace {

constexpr int Q6K_THREADS = 256, Q6K_ROWS = Q6K_THREADS / 32;   // one warp a row, 8 rows a block
constexpr int Q6K_U16 = 112;                                   // 210-byte block padded to 224 bytes
static_assert(QI6_K == 32 && QR6_K == 2 && VDR_Q6_K == 1, "Q6_K decode: 32 lanes cover one 256-value block");
static_assert(Q6K_THREADS == Q8S_THREADS, "the shared expert's q8s blocks in the gate|up launch");

// 0 = stock path, 1 = this kernel. Any other value is refused so a typo cannot silently change the answers.
inline int moe_sm86_mode() {
    static const int v = [] {
        const long long x = env_int("FNX_MOE_SM86", 0);
        if (x != 0 && x != 1)
            throw std::runtime_error("FNX_MOE_SM86: 0 (off) or 1 (bit-exact sm_86 Q6_K decode), got " + std::to_string(x));
        return (int) x;
    }();
    return v;
}
inline bool moe_sm86_on() { return moe_sm86_mode() == 1; }

inline bool q6k_layout_ok(const MoeW& w) {
    return w.ncols > 0 && w.ncols % 256 == 0 && w.row_a == (size_t) (w.ncols / 256) * 210;
}

// 2-byte-aligned 32-bit load, same bits as get_int_b2
__device__ __forceinline__ int q6k_ld_i32(const uint16_t* p, int i32) {
    return (int) p[2 * i32] | ((int) p[2 * i32 + 1] << 16);
}

// 105 uint16s = 210 bytes. lane 0..31, 4 rounds. Dead rows still join the copy so the warp stays converged.
__device__ __forceinline__ void q6k_copy_block(uint16_t* dst, const char* wrow, int kbx, int lane) {
    const uint16_t* src = reinterpret_cast<const uint16_t*>(wrow + (size_t) kbx * 210);
#pragma unroll
    for (int i = lane; i < 105; i += 32) dst[i] = src[i];
}

// one lane's slice of a staged Q6_K block: the same iqs mapping as vec_dot_q6_K_q8_1
struct Q6KSlice {
    int vl, vh;
    int sc0, sc1;
    float d;
    int bq8_offset;
};
__device__ __forceinline__ Q6KSlice q6k_slice(const uint16_t* blk, int iqs) {
    Q6KSlice s;
    const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
    const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
    const int vh_shift = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
    s.vl = q6k_ld_i32(blk, iqs);   // ql at uint16 offset 0
    s.vh = q6k_ld_i32(blk + 64, (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4)) >> vh_shift;
    const int8_t* scales = reinterpret_cast<const int8_t*>(blk + 96) + scale_offset;
    s.sc0 = scales[0];
    s.sc1 = scales[4];
    s.d = __half2float(__ushort_as_half(blk[104]));
    s.bq8_offset = bq8_offset;
    return s;
}

// vec_dot_q6_K_q8_1_impl_mmvq, then the same float ops: d8 * (dp4a * sc) summed over QR6_K, then d * sumf
__device__ __forceinline__ float q6k_dot_slice(const Q6KSlice& s, const block_q8_1* bq8_1, int iqs) {
    int u[QR6_K];
    float d8[QR6_K];
#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
        u[i] = get_int_b4(bq8_1[s.bq8_offset + 2 * i].qs, iqs % QI8_1);
        d8[i] = __low2float(bq8_1[s.bq8_offset + 2 * i].ds);
    }
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < QR6_K; ++i) {
        const int sc = i == 0 ? s.sc0 : s.sc1;
        const int vil = (s.vl >> (4 * i)) & 0x0F0F0F0F;
        const int vih = ((s.vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = qd_vsubss4((vil | vih), 0x20202020);
        sumf += d8[i] * (qd_dp4a(vi, u[i], 0) * sc);
    }
    return s.d * sumf;
}

// gate|up row: every k-block staged once, then every token of the job. kbx order matches job_rows (kbx = 0, 1, ...).
template <int TT>
__device__ __forceinline__ void q6k_gu_row(const char* wrow, bool live, int ncols, int n, const block_q8_1* y, const int* ys,
                                           int y_stride, float* tmp, uint16_t (*sm)[2][Q6K_U16], int warp, int lane) {
    const int bpr = ncols / 256;
    if (bpr <= 0) return;
    q6k_copy_block(sm[warp][0], wrow, 0, lane);
    __syncthreads();
    for (int kbx = 0; kbx < bpr; ++kbx) {
        if (kbx + 1 < bpr) q6k_copy_block(sm[warp][(kbx + 1) & 1], wrow, kbx + 1, lane);
        if (live) {
            const Q6KSlice sl = q6k_slice(sm[warp][kbx & 1], lane);
            const int kby = kbx * (256 / 32);
#pragma unroll 1
            for (int j = 0; j < TT; ++j) {
                if (j >= n) break;
                tmp[j] += q6k_dot_slice(sl, y + (size_t) ys[j] * y_stride + kby, lane);
            }
        }
        __syncthreads();
    }
}

template <int TT>
__global__ void __launch_bounds__(Q6K_THREADS, 3) k_moe_gu_q6k(MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs,
                                                             const block_q8_1* __restrict__ y, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ Job jb;
    __shared__ uint16_t sm[Q6K_ROWS][2][Q6K_U16];
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * Q6K_ROWS + warp;
    const bool live = row < w.nrows;
    const char* wr = moe_expert(w, jb.w) + (size_t) (live ? row : 0) * w.row_a;
    float tmp[TT] = {};
    q6k_gu_row<TT>(wr, live, w.ncols, jb.n, y, jb.y, w.ncols / 32, tmp, sm, warp, lane);
    job_store<32, TT>(tmp, jb.n, live, row, jb.out, out, w.nrows);
}

// shared-expert down rides in the first sd_rows of the grid, same as k_moe_gu_sd / k_moe_gu_q4k
template <int TT>
__global__ void __launch_bounds__(Q6K_THREADS, 3) k_moe_gu_q6k_sd(MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs,
                                                                const block_q8_1* __restrict__ y, float* __restrict__ out,
                                                                const ShexpDown sd, int sd_rows) {
    if ((int) blockIdx.y < sd_rows) {
        shexp_down_blocks<TT>(sd, blockIdx.y * gridDim.x + blockIdx.x, sd_rows * gridDim.x);
        return;
    }
    const int ji = blockIdx.y - sd_rows;
    if (ji >= *njobs) return;
    __shared__ Job jb;
    __shared__ uint16_t sm[Q6K_ROWS][2][Q6K_U16];
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * Q6K_ROWS + warp;
    const bool live = row < w.nrows;
    const char* wr = moe_expert(w, jb.w) + (size_t) (live ? row : 0) * w.row_a;
    float tmp[TT] = {};
    q6k_gu_row<TT>(wr, live, w.ncols, jb.n, y, jb.y, w.ncols / 32, tmp, sm, warp, lane);
    job_store<32, TT>(tmp, jb.n, live, row, jb.out, out, w.nrows);
}

__global__ void __launch_bounds__(Q6K_THREADS, 3) k_moe_gu_q6k_big(MoeW w, const BigJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                                 const block_q8_1* __restrict__ y, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ BigJob jb;
    __shared__ uint16_t sm[Q6K_ROWS][2][Q6K_U16];
    load_bigjob(jb, jobs + ji);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * Q6K_ROWS + warp;
    const bool live = row < w.nrows;
    const char* wr = moe_expert(w, jb.w) + (size_t) (live ? row : 0) * w.row_a;
#pragma unroll 1
    for (int b0 = 0; b0 < jb.n; b0 += MAXT) {
        const int nb = min(MAXT, jb.n - b0);
        float tmp[MAXT] = {};
        q6k_gu_row<MAXT>(wr, live, w.ncols, nb, y, jb.y + b0, w.ncols / 32, tmp, sm, warp, lane);
        job_store<32>(tmp, nb, live, row, jb.out + b0, out, w.nrows);
        __syncthreads();
    }
}

// down: Q6_K's 256-value block is wider than DN_U = 32, so unit u takes iqs [4u, 4u+4) of block u/8, matching
// unit_dot's reb-dual3090 split. The block's bytes are staged once per row; each unit unpacks its four slices
// once and dots them with every token. The unit sum order (k = 0 .. nb-1) is the stock kernel's.
constexpr int Q6K_DN_RPB = 32;   // ncols = 256 on 2 cards: 256 threads / 8 units
constexpr int Q6K_DN_BLOCKS = (FF_CARD_MAX + 255) / 256;
constexpr int Q6K_DN_U16 = Q6K_DN_BLOCKS * Q6K_U16;

template <bool PRE>
__global__ void __launch_bounds__(DN_THREADS) k_moe_down_q6k(MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs,
                                                            const float* __restrict__ gu, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ Job jb;
    __shared__ block_q8_1 hq[MAXT][DN_MAXB];
    __shared__ uint16_t wsm[Q6K_DN_RPB][Q6K_DN_U16];
    extern __shared__ float dn_part[];
    float(*part)[DN_THREADS] = reinterpret_cast<float(*)[DN_THREADS]>(dn_part);
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();
    const int ffs = w.ncols, nb = ffs / DN_U, n = jb.n;
    if constexpr (PRE) {
        static_assert(sizeof(block_q8_1) == 36, "a q8_1 block is 9 words");
        for (int q = threadIdx.x; q < n * nb * 9; q += DN_THREADS) {
            const int jb9 = q / 9, j = jb9 / nb, b = jb9 % nb;
            reinterpret_cast<int*>(&hq[j][b])[q % 9] = reinterpret_cast<const int*>(&g_moe_hq[jb.y[j]][b])[q % 9];
        }
    } else {
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        for (int q = warp; q < n * nb; q += DN_THREADS / 32) {
            const int j = q / nb, b = q % nb;
            const float* g = gu + (size_t) jb.y[j] * 2 * ffs;
            const float xi = silu_(g[b * 32 + lane]) * g[ffs + b * 32 + lane];
            const float amax = wmax(fabsf(xi)), sm = wsum(xi);
            const float d = amax / 127.0f;
            hq[j][b].qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
            if (lane == 0) hq[j][b].ds = make_half2(__float2half(d), __float2half(sm));
        }
    }
    __syncthreads();
    const int rpb = DN_THREADS / nb, r = threadIdx.x / nb, u = threadIdx.x % nb;
    const int row = blockIdx.x * rpb + r;
    const bool live = r < rpb && row < w.nrows;
    const int bpr = ffs / 256;
    const char* wr = moe_expert(w, jb.w) + (size_t) (live ? row : 0) * w.row_a;
    // stage every Q6_K block of this row: rpb rows, each thread copies a stripe of its row's uint16s
    if (r < rpb && r < Q6K_DN_RPB) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(wr);
        const int n16 = bpr * 105;
        for (int i = u; i < n16; i += nb) {
            const int blk = i / 105, off = i % 105;
            wsm[r][blk * Q6K_U16 + off] = src[blk * 105 + off];
        }
    }
    __syncthreads();
    if (live && r < Q6K_DN_RPB) {
        constexpr int cpu = (QI6_K / VDR_Q6_K) / (256 / DN_U);   // 4
        const int kbx = u / (256 / DN_U), c0 = (u % (256 / DN_U)) * cpu;
        Q6KSlice sl[cpu];
#pragma unroll
        for (int i = 0; i < cpu; ++i) sl[i] = q6k_slice(wsm[r] + kbx * Q6K_U16, c0 + i);
        for (int j = 0; j < n; ++j) {
            float s = 0.f;
#pragma unroll
            for (int i = 0; i < cpu; ++i) s += q6k_dot_slice(sl[i], hq[j] + kbx * (256 / 32), c0 + i);
            part[j][threadIdx.x] = s;
        }
    }
    __syncthreads();
    for (int e = threadIdx.x; e < n * rpb; e += DN_THREADS) {
        const int j = e / rpb, rr = e % rpb, orow = blockIdx.x * rpb + rr;
        if (orow >= w.nrows) continue;
        float s = 0.f;
        for (int k = 0; k < nb; ++k) s += part[j][rr * nb + k];
        out[(size_t) jb.out[j] * w.nrows + orow] = s;
    }
}

__global__ void __launch_bounds__(DN_THREADS) k_moe_down_q6k_big(MoeW w, const BigJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                                const float* __restrict__ gu, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ BigJob jb;
    __shared__ block_q8_1 hq[MAXT][DN_MAXB];
    __shared__ float part[MAXT][DN_THREADS];
    __shared__ uint16_t wsm[Q6K_DN_RPB][Q6K_DN_U16];
    load_bigjob(jb, jobs + ji);
    const int ffs = w.ncols, nb = ffs / DN_U, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int rpb = DN_THREADS / nb, r = threadIdx.x / nb, u = threadIdx.x % nb;
    const int row = blockIdx.x * rpb + r;
    const bool live = r < rpb && row < w.nrows;
    const int bpr = ffs / 256;
    const char* wr = moe_expert(w, jb.w) + (size_t) (live ? row : 0) * w.row_a;
    if (r < rpb && r < Q6K_DN_RPB) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(wr);
        const int n16 = bpr * 105;
        for (int i = u; i < n16; i += nb) {
            const int blk = i / 105, off = i % 105;
            wsm[r][blk * Q6K_U16 + off] = src[blk * 105 + off];
        }
    }
    __syncthreads();
    constexpr int cpu = (QI6_K / VDR_Q6_K) / (256 / DN_U);
    Q6KSlice sl[cpu];
    const int kbx = u / (256 / DN_U), c0 = (u % (256 / DN_U)) * cpu;
    if (live && r < Q6K_DN_RPB) {
#pragma unroll
        for (int i = 0; i < cpu; ++i) sl[i] = q6k_slice(wsm[r] + kbx * Q6K_U16, c0 + i);
    }
#pragma unroll 1
    for (int b0 = 0; b0 < jb.n; b0 += MAXT) {
        const int n = min(MAXT, jb.n - b0);
        for (int q = warp; q < n * nb; q += DN_THREADS / 32) {
            const int j = q / nb, b = q % nb;
            const float* g = gu + (size_t) jb.y[b0 + j] * 2 * ffs;
            const float xi = silu_(g[b * 32 + lane]) * g[ffs + b * 32 + lane];
            const float amax = wmax(fabsf(xi)), smv = wsum(xi);
            const float d = amax / 127.0f;
            hq[j][b].qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
            if (lane == 0) hq[j][b].ds = make_half2(__float2half(d), __float2half(smv));
        }
        __syncthreads();
        if (live && r < Q6K_DN_RPB)
            for (int j = 0; j < n; ++j) {
                float s = 0.f;
#pragma unroll
                for (int i = 0; i < cpu; ++i) s += q6k_dot_slice(sl[i], hq[j] + kbx * (256 / 32), c0 + i);
                part[j][threadIdx.x] = s;
            }
        __syncthreads();
        for (int e = threadIdx.x; e < n * rpb; e += DN_THREADS) {
            const int j = e / rpb, rr = e % rpb, orow = blockIdx.x * rpb + rr;
            if (orow >= w.nrows) continue;
            float s = 0.f;
            for (int k = 0; k < nb; ++k) s += part[j][rr * nb + k];
            out[(size_t) jb.out[b0 + j] * w.nrows + orow] = s;
        }
        __syncthreads();
    }
}

void gu_q6k_launch(int T, const MoeW& w, const Job* jobs, const int* njobs, int njobs_max, const block_q8_1* y, float* out,
                   cudaStream_t s, const ShexpDown& sd = ShexpDown{}) {
    if (!q6k_layout_ok(w) || w.ncols != N) throw std::runtime_error("moe gate|up q6_K sm86: row layout");
    const int gx = (w.nrows + Q6K_ROWS - 1) / Q6K_ROWS, sd_blocks = (sd.rows + Q8S_THREADS / 32 - 1) / (Q8S_THREADS / 32);
    const int sd_rows = sd.rows ? (sd_blocks + gx - 1) / gx : 0;
    const dim3 grid(gx, njobs_max + sd_rows);
#define FNX_Q6G(t)                                                                                                                         \
    case t:                                                                                                                                \
        if (sd_rows) k_moe_gu_q6k_sd<t><<<grid, Q6K_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows);                                 \
        else k_moe_gu_q6k<t><<<grid, Q6K_THREADS, 0, s>>>(w, jobs, njobs, y, out);                                                         \
        break;
    switch (T) {
        FNX_Q6G(1) FNX_Q6G(2) FNX_Q6G(3) FNX_Q6G(4) FNX_Q6G(5) FNX_Q6G(6) FNX_Q6G(7) FNX_Q6G(8)
        FNX_Q6G(9) FNX_Q6G(10) FNX_Q6G(11) FNX_Q6G(12) FNX_Q6G(13) FNX_Q6G(14) FNX_Q6G(15) FNX_Q6G(16)
        default: throw std::runtime_error("moe gate|up q6_K sm86: T out of range");
    }
#undef FNX_Q6G
}

void moe_down_q6k_launch(const MoeW& w, const Job* jobs, const int* njobs, int njobs_max, const float* gu, float* out, cudaStream_t s,
                         int T) {
    if (!unit_ok<T_Q6_K>(DN_U) || w.ncols / DN_U > DN_MAXB)
        throw std::runtime_error("moe_down q6_K sm86: shape or type does not fit the units");
    if (!q6k_layout_ok(w)) throw std::runtime_error("moe_down q6_K sm86: row layout");
    const int rpb = DN_THREADS / (w.ncols / DN_U), nh = njobs_max * (w.ncols / DN_U);
    if (rpb > Q6K_DN_RPB) throw std::runtime_error("moe_down q6_K sm86: more rows a block than the weight tile holds");
    const dim3 grid((w.nrows + rpb - 1) / rpb, njobs_max);
    const size_t smem = sizeof(float) * T * DN_THREADS;
    if (T > 8) {
        if (njobs_max > MAXT * TOPK) throw std::runtime_error("moe_down: more pairs than g_moe_hq holds");
        k_moe_h<<<(nh + 7) / 8, 256, 0, s>>>(gu, w.ncols, njobs_max);
        k_moe_down_q6k<true><<<grid, DN_THREADS, smem, s>>>(w, jobs, njobs, gu, out);
    } else {
        k_moe_down_q6k<false><<<grid, DN_THREADS, smem, s>>>(w, jobs, njobs, gu, out);
    }
}

void moe_q6k_launch_big(bool down, const MoeW& w, const BigJob* jobs, const int* njobs, int njobs_cap, const void* in, float* out,
                        cudaStream_t s) {
    if (down) {
        if (!unit_ok<T_Q6_K>(DN_U) || w.ncols / DN_U > DN_MAXB)
            throw std::runtime_error("moe_down q6_K sm86: shape or type does not fit the units");
        if (!q6k_layout_ok(w)) throw std::runtime_error("moe_down q6_K sm86: row layout");
        const int rpb = DN_THREADS / (w.ncols / DN_U);
        if (rpb > Q6K_DN_RPB) throw std::runtime_error("moe_down q6_K sm86: more rows a block than the weight tile holds");
        k_moe_down_q6k_big<<<dim3((w.nrows + rpb - 1) / rpb, njobs_cap), DN_THREADS, 0, s>>>(w, jobs, njobs, (const float*) in, out);
        return;
    }
    if (!q6k_layout_ok(w) || w.ncols != N) throw std::runtime_error("moe gate|up q6_K sm86: row layout");
    k_moe_gu_q6k_big<<<dim3((w.nrows + Q6K_ROWS - 1) / Q6K_ROWS, njobs_cap), Q6K_THREADS, 0, s>>>(w, jobs, njobs,
                                                                                               (const block_q8_1*) in, out);
}

}  // namespace
