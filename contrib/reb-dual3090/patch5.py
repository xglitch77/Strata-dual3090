import re,io
S='src/engine/src/split/src/'
def sub(f,a,b,cnt=1):
    p=S+f; t=open(p,encoding='utf-8').read()
    n=t.count(a)
    assert n>=1,(f,a[:60],n)
    t=t.replace(a,b) if cnt==0 else t.replace(a,b,cnt)
    open(p,'w',encoding='utf-8',newline='').write(t); print('ok',f,n)
# 1 accept Q6_K experts
sub('model.cpp','const uint32_t ok[] = {T_Q4_K, T_Q5_K,','const uint32_t ok[] = {T_Q4_K, T_Q5_K, T_Q6_K,')
sub('engine.cu','(L.gu_e.type == T_Q5_K || L.gu_e.type == T_Q5_1','(L.gu_e.type == T_Q5_K || L.gu_e.type == T_Q6_K || L.gu_e.type == T_Q5_1')
# 2 dispatch
sub('kernels.cu','        case T_Q5_K: moe_launch<T_Q5_K>(down, w, jobs, njobs, njobs_max, in, (float*) out, s, T); break;\n',
    '        case T_Q5_K: moe_launch<T_Q5_K>(down, w, jobs, njobs, njobs_max, in, (float*) out, s, T); break;\n        case T_Q6_K: moe_launch<T_Q6_K>(down, w, jobs, njobs, njobs_max, in, (float*) out, s, T); break;   // reb-dual3090\n')
sub('kernels.cu','        case T_Q5_K: gu_sd_launch<T_Q5_K>(T, w, jobs, njobs, njobs_max, y, gu, s, sd); break;\n',
    '        case T_Q5_K: gu_sd_launch<T_Q5_K>(T, w, jobs, njobs, njobs_max, y, gu, s, sd); break;\n        case T_Q6_K: gu_sd_launch<T_Q6_K>(T, w, jobs, njobs, njobs_max, y, gu, s, sd); break;   // reb-dual3090\n')
sub('kernels.cu','        case T_Q5_K: moe_launch_big<T_Q5_K>(down, w, jobs, njobs, njobs_cap, in, (float*) out, s); break;\n',
    '        case T_Q5_K: moe_launch_big<T_Q5_K>(down, w, jobs, njobs, njobs_cap, in, (float*) out, s); break;\n        case T_Q6_K: moe_launch_big<T_Q6_K>(down, w, jobs, njobs, njobs_cap, in, (float*) out, s); break;   // reb-dual3090\n')
sub('moe_mma.cu','        case T_Q5_K: mma_launch<T_Q5_K>(w, jobs, njobs, njobs_cap, x, out, s); break;\n',
    '        case T_Q5_K: mma_launch<T_Q5_K>(w, jobs, njobs, njobs_cap, x, out, s); break;\n        case T_Q6_K: mma_launch<T_Q6_K>(w, jobs, njobs, njobs_cap, x, out, s); break;   // reb-dual3090\n')
# 3 unit_dot for blocks wider than the unit (Q6_K: 256-wide blocks, 32-column units): a unit takes 1/(qk/U) of the block's vdot calls
sub('moe.cuh','''    } else {
        __trap();   // a type whose blocks are wider than the unit: the launcher refuses it''','''    } else if constexpr (qk % U == 0 && (qi / vdr) % (qk / U) == 0) {
        // reb-dual3090: a block wider than the unit (Q6_K's 256 under DN_U = 32). The block's qi / vdr vdot calls are
        // dealt to its qk / U units; the calls of all units add up to the block's dot (each call reads the q8_1 blocks
        // its own iqs names), so the row sum over units is unchanged.
        constexpr int upb = qk / U, cpu = (qi / vdr) / upb;
        const int kbx = u / upb, c0 = (u % upb) * cpu;
#pragma unroll
        for (int i = 0; i < cpu; ++i) s += vdot<type>(wrow, y + kbx * (qk / QK8_1), kbx, vdr * (c0 + i));
    } else {
        __trap();   // a type whose blocks are wider than the unit: the launcher refuses it''')
sub('moe.cuh','template <GgmlType type> constexpr bool unit_ok(int U) { return U % qtraits<type>::qk == 0; }',
 'template <GgmlType type> constexpr bool unit_ok(int U) { return U % qtraits<type>::qk == 0 || (qtraits<type>::qk % U == 0 && (qtraits<type>::qi / vdr_of<type>()) % (qtraits<type>::qk / U) == 0); }')
# 4 MMA tile for Q6_K
tile=r'''
// reb-dual3090: Q6_K (210 bytes: ql[128], qh[64], scales[16] int8, d f16). Rows of 210 bytes are only 2-byte aligned,
// so the 16-byte pieces are read as 8 u16. A 64-column step m = (k0 % 256) / 64 is half n = m / 2, part m % 2; thread
// part i takes l = 16 i + [0, 16): columns l and 32 + l (m even: low nibbles, qh bits 0-1 / 2-3, scales i / i + 2) or
// 64 + l and 96 + l (m odd: high nibbles, qh bits 4-5 / 6-7, scales i + 4 / i + 6) of the half, as dequantize_row_q6_K.
__device__ __forceinline__ uint4 mm_ld16_u16(const uint8_t* p) {
    const uint16_t* q = reinterpret_cast<const uint16_t*>(p);
    uint4 r;
    r.x = (uint32_t) q[0] | ((uint32_t) q[1] << 16);
    r.y = (uint32_t) q[2] | ((uint32_t) q[3] << 16);
    r.z = (uint32_t) q[4] | ((uint32_t) q[5] << 16);
    r.w = (uint32_t) q[6] | ((uint32_t) q[7] << 16);
    return r;
}
template <> struct MmTile<T_Q6_K> {
    uint4 qa, qb, qh;
    float da, db;
    bool live;
    __device__ __forceinline__ void fetch(const char* we, size_t row_a, int nrows, int row0, int k0, int) {
        const int r = mm_kq_row(), i = mm_kq_part(), row = row0 + r;
        const int m = (k0 % 256) / 64, n = m / 2, odd = m % 2, l0 = 16 * i;
        live = row < nrows;
        if (live) {
            const uint8_t* b = (const uint8_t*) we + (size_t) row * row_a + (size_t) (k0 / 256) * 210;
            qa = mm_ld16_u16(b + 64 * n + l0);
            qb = mm_ld16_u16(b + 64 * n + 32 + l0);
            qh = mm_ld16_u16(b + 128 + 32 * n + l0);
            const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(b + 208)));
            const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192 + 8 * n + i + 4 * odd);
            da = d * (float) sc[0];
            db = d * (float) sc[2];
        }
    }
    __device__ __forceinline__ void put(int k0, int, __half* sw) const {
        const int r = mm_kq_row(), i = mm_kq_part();
        const int odd = ((k0 % 256) / 64) % 2, l0 = 16 * i, ns = 4 * odd, hs = 4 * odd;
        __half2 lo[8], hi[8];
        if (live) {
            const __half2 d1 = __float2half2_rn(da), n1 = __float2half2_rn(-32.0f * da);
            const __half2 d2 = __float2half2_rn(db), n2 = __float2half2_rn(-32.0f * db);
            const uint32_t a4[4] = {qa.x, qa.y, qa.z, qa.w}, b4[4] = {qb.x, qb.y, qb.z, qb.w}, h4[4] = {qh.x, qh.y, qh.z, qh.w};
            const __half2 k = mm_k1024();
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t a = ((a4[w] >> ns) & 0x0F0F0F0Fu) | (((h4[w] >> hs) & 0x03030303u) << 4);
                const uint32_t b = ((b4[w] >> ns) & 0x0F0F0F0Fu) | (((h4[w] >> (hs + 2)) & 0x03030303u) << 4);
                __half2 x0, x1;
                mm_bytes_h2(a, k, x0, x1);
                lo[2 * w] = __hfma2(x0, d1, n1);
                lo[2 * w + 1] = __hfma2(x1, d1, n1);
                mm_bytes_h2(b, k, x0, x1);
                hi[2 * w] = __hfma2(x0, d2, n2);
                hi[2 * w + 1] = __hfma2(x1, d2, n2);
            }
        } else {
#pragma unroll
            for (int l = 0; l < 8; ++l) lo[l] = hi[l] = __float2half2_rn(0.f);
        }
        __half* dst = sw + r * MM_LD + l0;
        mm_store8(dst, lo);
        mm_store8(dst + 32, hi);
    }
};
template <> struct MmTile<T_Q5_1> {'''
sub('moe_mma.cuh','\ntemplate <> struct MmTile<T_Q5_1> {',tile)
