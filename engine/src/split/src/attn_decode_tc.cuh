// Tensor-core decode / MTP-verify attention (FNX_ATTN_TC, default off). Included by kernels.cu after the CUDA-core
// split-K kernel k_attn_part. Same grid, same acc / mz layout, same k_attn_local combine: one block per (split, row,
// KV head) walks that split's QSA-selected (or dense owned) positions in tiles of AD_CH, for the KV head's ATT_QPK
// query heads as rows of a 16-row MMA tile.
//
// Why M is the query heads, not the verify rows: each window row has its own QSA cell list, so T rows cannot share a
// K/V tile. ATT_QPK is 8 on Qwen4-35B-A3B (16 query heads, 2 KV heads); the other 8 MMA rows are zero-padded.
//
// Math is the prefill kernel's (attn_prompt.cuh): S = q k^T and O += p v as f16 x f16 with f32 accumulate, q and p
// rounded to f16. On sm_80+ nvcuda::wmma::mma_sync is mma.sync.aligned.m16n8k16 (two of them make the 16x16x16
// WMMA tile) and load_matrix_sync is ldmatrix. Gather of the selected rows is cp.async into shared memory, then
// dequant of int8 K/V to f16. HIP and arch < 80 keep k_attn_part.
//
// The output is not bit-identical to k_attn_part: Q and P are f16, the head-dimension reduction is an MMA tree
// rather than a 256-wide CUDA-core loop, and the online-softmax tile is 32 positions with a 16-lane row reduce
// rather than 32 positions with a full-warp reduce. FNX_ATTN_TC=2 runs both and logs the max abs diff.
#pragma once

#if !FNX_HIP && FNX_ARCH >= 80

namespace {

constexpr int AD_CH = 32;                  // positions per tile (two 16-row MMA n-tiles; matches ATT_CH)
constexpr int AD_NPT = AD_CH / 16;
constexpr int AD_THREADS = 256;
constexpr int AD_LD = HD + 8;              // halves per Q / K / V row (multiple of 8, 16-byte rows)
constexpr int AD_LDF = HD + 4;             // floats per row of the f32 staging tile
constexpr int AD_PLD = AD_CH + 8;          // halves per P row
constexpr int AD_RAW = HD;                 // int8 codes per staged K/V row
constexpr size_t AD_SMEM = sizeof(__half) * (16 * AD_LD + AD_CH * AD_LD + 16 * AD_PLD) +
                           sizeof(float) * (16 * AD_LDF + 3 * 16) +
                           sizeof(int8_t) * (AD_CH * AD_RAW) + sizeof(__half) * (AD_CH * (HD / KV8_GROUP));
static_assert(ATT_QPK <= 16, "a KV head's query heads in one 16-row MMA tile");
static_assert(AD_THREADS / 32 * 2 * 16 == HD, "eight warps of two 16-column O tiles");
static_assert(AD_THREADS / 32 * AD_CH <= AD_LDF && AD_CH % 16 == 0, "the S partials of a tile side by side in st");
static_assert(HD % 16 == 0 && AD_LD % 8 == 0, "cp.async 16-byte pieces and ldmatrix 8-half rows");
static_assert(AD_SMEM <= 96 * 1024, "k_attn_part_tc shared memory fits sm_86's 99 KB opt-in");

__device__ __forceinline__ void ad_cp16(void* smem, const void* gmem, bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
#else
    if (valid) *reinterpret_cast<uint4*>(smem) = *reinterpret_cast<const uint4*>(gmem);
    else *reinterpret_cast<uint4*>(smem) = make_uint4(0, 0, 0, 0);
#endif
}
__device__ __forceinline__ void ad_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
__device__ __forceinline__ void ad_cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::);
#endif
}

// Stage `nr` selected K or V rows of this card into f16 kv[AD_CH][AD_LD]. int8 rows go through a raw byte tile
// (cp.async) and a per-group scale tile, then dequant; f16 rows cp.async straight into kv. Positions past nr, and
// the LD padding, are zero. Caller syncthreads after this returns.
__device__ __forceinline__ void ad_stage_rows(__half* kv, int8_t* raw, __half* sc, const __half* base, const KvPages& g,
                                              const int* list, int c0, int nr, int kvh, int tid) {
    if (g.q8) {
        const int8_t* codes = reinterpret_cast<const int8_t*>(base);
        // 16-byte pieces of the 32 x 256 codes: 512 pieces, 256 threads, two each
        for (int e = tid; e < AD_CH * (HD / 16); e += AD_THREADS) {
            const int pp = e / (HD / 16), d16 = e % (HD / 16);
            const bool ok = pp < nr;
            const int pos = ok ? (list ? list[c0 + pp] : c0 + pp) : 0;
            const int8_t* src = codes + (ok ? kvq_row(g, pos) + (size_t) kvh * HD + d16 * 16 : 0);
            ad_cp16(raw + pp * AD_RAW + d16 * 16, src, ok);
        }
        // eight f16 scales a row (KV8_GROUP=32): one 16-byte copy per live row
        if (tid < AD_CH) {
            const bool ok = tid < nr;
            const int pos = ok ? (list ? list[c0 + tid] : c0 + tid) : 0;
            const __half* src = base + (ok ? kvq_scale(g, pos) + (size_t) kvh * (HD / KV8_GROUP) : 0);
            ad_cp16(sc + tid * (HD / KV8_GROUP), src, ok);
        }
        ad_cp_commit();
        ad_cp_wait();
        __syncthreads();   // every thread's cp.async of codes and scales is visible
        for (int e = tid; e < AD_CH * HD; e += AD_THREADS) {
            const int pp = e / HD, d = e % HD;
            __half h = __float2half_rn(0.f);
            if (pp < nr) {
                const float s = __half2float(sc[pp * (HD / KV8_GROUP) + d / KV8_GROUP]);
                h = __float2half_rn((float) raw[pp * AD_RAW + d] * s);
            }
            kv[pp * AD_LD + d] = h;
        }
        for (int e = tid; e < AD_CH * (AD_LD - HD); e += AD_THREADS) {
            const int pp = e / (AD_LD - HD), d = HD + e % (AD_LD - HD);
            kv[pp * AD_LD + d] = __float2half_rn(0.f);
        }
        return;
    }
    // f16: 8-half (16-byte) pieces of 32 x 256, plus a zero pad of the LD tail
    for (int e = tid; e < AD_CH * (HD / 8); e += AD_THREADS) {
        const int pp = e / (HD / 8), d8 = e % (HD / 8);
        const bool ok = pp < nr;
        const int pos = ok ? (list ? list[c0 + pp] : c0 + pp) : 0;
        const __half* src = base + (ok ? kvp_row(g, pos) + (size_t) kvh * HD + d8 * 8 : 0);
        ad_cp16(kv + pp * AD_LD + d8 * 8, src, ok);
    }
    ad_cp_commit();
    ad_cp_wait();
    for (int e = tid; e < AD_CH * (AD_LD - HD); e += AD_THREADS) {
        const int pp = e / (AD_LD - HD), d = HD + e % (AD_LD - HD);
        kv[pp * AD_LD + d] = __float2half_rn(0.f);
    }
}

__global__ void __launch_bounds__(AD_THREADS) k_attn_part_tc(const float* __restrict__ qg, const __half* __restrict__ kc,
                                                             const __half* __restrict__ vc, KvPages g, float* acc_out,
                                                             AttPart* mz_out, int nq, int q0, int nkv, int kv0,
                                                             const int* pos0p, const int* __restrict__ cells,
                                                             const int* __restrict__ n_cells, int card, LaneRows lr) {
    using namespace nvcuda;
    extern __shared__ __align__(16) unsigned char ad_smem[];
    __half* qh = reinterpret_cast<__half*>(ad_smem);            // [16][AD_LD]
    __half* kv = qh + 16 * AD_LD;                               // [AD_CH][AD_LD]
    __half* ph = kv + AD_CH * AD_LD;                            // [16][AD_PLD]
    float* st = reinterpret_cast<float*>(ph + 16 * AD_PLD);     // [16][AD_LDF]
    float* sm = st + 16 * AD_LDF;                               // [16]
    float* sz = sm + 16;
    float* ssc = sz + 16;
    int8_t* raw = reinterpret_cast<int8_t*>(ssc + 16);          // [AD_CH][HD] int8 staging
    __half* scs = reinterpret_cast<__half*>(raw + AD_CH * AD_RAW);   // [AD_CH][HD/KV8_GROUP]

    const int s = blockIdx.x, t = blockIdx.y, kvl = blockIdx.z, tid = threadIdx.x, warp = tid >> 5;
    g = row_pages(g, lr, t);
    const int* list = cells && n_cells[t] >= 0 ? cells + (size_t) t * QSA_MAXSEL : nullptr;
    const int ctx = list ? n_cells[t] : kv_owned(row_pos(lr, pos0p, t), card);
    const int g0 = max(q0, (kv0 + kvl) * ATT_QPK), g1 = min(q0 + nq, (kv0 + kvl + 1) * ATT_QPK);
    const int h0 = g0 - q0, nh = g1 - g0;
    const int kvh = kv0 + kvl;
    (void) nkv;
    const int len = ((ctx + ATT_SPLITS - 1) / ATT_SPLITS + ATT_CH - 1) / ATT_CH * ATT_CH;
    const int p0 = s * len, p1 = min(ctx, p0 + len);

    for (int e = tid; e < 16 * HD; e += AD_THREADS) {
        const int r = e / HD, d = e % HD;
        const float x = r < nh ? qg[((size_t) t * nq + h0 + r) * 2 * HD + d] : 0.f;
        qh[r * AD_LD + d] = __float2half_rn(x);
    }
    for (int e = tid; e < 16 * (AD_LD - HD); e += AD_THREADS) {
        const int r = e / (AD_LD - HD), d = HD + e % (AD_LD - HD);
        qh[r * AD_LD + d] = __float2half_rn(0.f);
    }
    if (tid < 16) {
        sm[tid] = -INFINITY;
        sz[tid] = 0.f;
    }
    const int orow = tid / 16, ocol = tid % 16;
    float o[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) o[j] = 0.f;
    const float scale = rsqrtf((float) HD);

    for (int c0 = p0; c0 < p1; c0 += AD_CH) {
        const int np = min(AD_CH, p1 - c0);
        __syncthreads();
        ad_stage_rows(kv, raw, scs, kc, g, list, c0, np, kvh, tid);
        __syncthreads();
        // S partials: warp w takes dimensions [32 w, 32 w + 32) (two k-steps) for each 16-position tile
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> fs[AD_NPT];
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) wmma::load_matrix_sync(fa[ks], qh + warp * 32 + ks * 16, AD_LD);
#pragma unroll
            for (int pt = 0; pt < AD_NPT; ++pt) {
                wmma::fill_fragment(fs[pt], 0.f);
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    wmma::load_matrix_sync(fb, kv + pt * 16 * AD_LD + warp * 32 + ks * 16, AD_LD);
                    wmma::mma_sync(fs[pt], fa[ks], fb, fs[pt]);
                }
                wmma::store_matrix_sync(st + warp * AD_CH + pt * 16, fs[pt], AD_LDF, wmma::mem_row_major);
            }
        }
        __syncthreads();
        {
            const int r = tid / 16, c = tid % 16;
            float sv[AD_NPT], mx = -INFINITY;
#pragma unroll
            for (int u = 0; u < AD_NPT; ++u) {
                float sacc = 0.f;
#pragma unroll
                for (int w = 0; w < AD_THREADS / 32; ++w) sacc += st[r * AD_LDF + w * AD_CH + u * 16 + c];
                sv[u] = c + 16 * u < np ? sacc * scale : -INFINITY;
                mx = fmaxf(mx, sv[u]);
            }
#pragma unroll
            for (int off = 8; off; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off, 16));
            const float mo = sm[r], mn = fmaxf(mo, mx);
            float ps = 0.f;
#pragma unroll
            for (int u = 0; u < AD_NPT; ++u) {
                const float p = sv[u] == -INFINITY ? 0.f : __expf(sv[u] - mn);
                ps += p;
                ph[r * AD_PLD + u * 16 + c] = __float2half_rn(p);
            }
#pragma unroll
            for (int off = 8; off; off >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, off, 16);
            __syncwarp();
            if (c == 0) {
                const float scv = mo == -INFINITY ? 0.f : __expf(mo - mn);
                ssc[r] = scv;
                sz[r] = sz[r] * scv + ps;
                sm[r] = mn;
            }
        }
        __syncthreads();
        ad_stage_rows(kv, raw, scs, vc, g, list, c0, np, kvh, tid);
        __syncthreads();
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fp[AD_NPT];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fv;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> fo;
#pragma unroll
            for (int ks = 0; ks < AD_NPT; ++ks) wmma::load_matrix_sync(fp[ks], ph + ks * 16, AD_PLD);
#pragma unroll
            for (int ct = 0; ct < 2; ++ct) {
                const int d0 = warp * 32 + ct * 16;
                wmma::fill_fragment(fo, 0.f);
#pragma unroll
                for (int ks = 0; ks < AD_NPT; ++ks) {
                    wmma::load_matrix_sync(fv, kv + ks * 16 * AD_LD + d0, AD_LD);
                    wmma::mma_sync(fo, fp[ks], fv, fo);
                }
                wmma::store_matrix_sync(st + d0, fo, AD_LDF, wmma::mem_row_major);
            }
        }
        __syncthreads();
        const float scv = ssc[orow];
#pragma unroll
        for (int j = 0; j < 16; ++j) o[j] = fmaf(o[j], scv, st[orow * AD_LDF + ocol + 16 * j]);
    }

    // per-split accumulators, same layout as k_attn_part: acc[slot][HD], mz[slot] = {m, z}
    if (orow < nh) {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const size_t slot = ((size_t) t * nq + h0 + orow) * ATT_SPLITS + s;
            acc_out[slot * HD + ocol + 16 * j] = o[j];
        }
        if (ocol == 0) mz_out[((size_t) t * nq + h0 + orow) * ATT_SPLITS + s] = AttPart{sm[orow], sz[orow]};
    }
}

// max |a-b| over n floats, and over nm AttPart m and z, written to out[0..2]
__global__ void k_attn_part_diff(const float* __restrict__ a, const float* __restrict__ b, int n, const AttPart* __restrict__ ma,
                                 const AttPart* __restrict__ mb, int nm, float* __restrict__ out) {
    float dm = 0.f, dM = 0.f, dZ = 0.f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        dm = fmaxf(dm, fabsf(a[i] - b[i]));
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nm; i += gridDim.x * blockDim.x) {
        const float am = ma[i].m, bm = mb[i].m;
        if (!(am == -INFINITY && bm == -INFINITY)) dM = fmaxf(dM, fabsf(am - bm));
        dZ = fmaxf(dZ, fabsf(ma[i].z - mb[i].z));
    }
    // block reduce via shared, then atomic to out
    __shared__ float shm[3][32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off; off >>= 1) {
        dm = fmaxf(dm, __shfl_xor_sync(0xffffffffu, dm, off));
        dM = fmaxf(dM, __shfl_xor_sync(0xffffffffu, dM, off));
        dZ = fmaxf(dZ, __shfl_xor_sync(0xffffffffu, dZ, off));
    }
    if (lane == 0) {
        shm[0][warp] = dm;
        shm[1][warp] = dM;
        shm[2][warp] = dZ;
    }
    __syncthreads();
    if (warp == 0) {
        dm = lane < (blockDim.x + 31) / 32 ? shm[0][lane] : 0.f;
        dM = lane < (blockDim.x + 31) / 32 ? shm[1][lane] : 0.f;
        dZ = lane < (blockDim.x + 31) / 32 ? shm[2][lane] : 0.f;
#pragma unroll
        for (int off = 16; off; off >>= 1) {
            dm = fmaxf(dm, __shfl_xor_sync(0xffffffffu, dm, off));
            dM = fmaxf(dM, __shfl_xor_sync(0xffffffffu, dM, off));
            dZ = fmaxf(dZ, __shfl_xor_sync(0xffffffffu, dZ, off));
        }
        if (lane == 0) {
            atomicMax(reinterpret_cast<int*>(out), __float_as_int(dm));
            atomicMax(reinterpret_cast<int*>(out + 1), __float_as_int(dM));
            atomicMax(reinterpret_cast<int*>(out + 2), __float_as_int(dZ));
        }
    }
}

}  // namespace

#endif  // !FNX_HIP && FNX_ARCH >= 80
