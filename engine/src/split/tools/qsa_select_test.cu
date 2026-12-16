// REB review: checks k_idx_score_rows / k_idx_select_v2 (qsa.cuh) against the original k_idx_score / k_idx_select on one
// card: bit-identical scores and identical cells, on random, tie-heavy, zero and misaligned rows, both cards' halves,
// single-lane and per-row-lane page tables; then times both at a 1M context (T = 5 rows, as a verify window).
// GPU program: build only; run it only with Strata stopped. Exit code 0: all equal.
#ifndef FNX_KPART
#define FNX_KPART 99   // no launcher part: just kernels.cu's kernels (qsa.cuh among them) in this unit
#endif
#include "../src/kernels.cu"

#include <cstdint>
#include <random>

namespace fnx {   // defined in kernels.cu part 0, which this unit does not compile; the test never uses the twins
std::vector<Q8Twin>& q8_twins() {
    static std::vector<Q8Twin> v;
    return v;
}
}  // namespace fnx

using namespace fnx;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA %s at %d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)

static int fails = 0;

static bool same_cells(const std::vector<int>& a, const std::vector<int>& b, const std::vector<int>& na, const std::vector<int>& nb, int T) {
    for (int t = 0; t < T; ++t) {
        if (na[t] != nb[t]) { std::printf("  row %d: n_cells %d vs %d\n", t, na[t], nb[t]); return false; }
        for (int i = 0; i < na[t]; ++i)
            if (a[(size_t) t * QSA_MAXSEL + i] != b[(size_t) t * QSA_MAXSEL + i]) { std::printf("  row %d cell %d: %d vs %d\n", t, i, a[(size_t) t * QSA_MAXSEL + i], b[(size_t) t * QSA_MAXSEL + i]); return false; }
    }
    return true;
}

// select: rows of scores (host), positions p0 + t, both kernels, both cards
static void test_select(const char* name, const std::vector<float>& h, int max_pools, int T, int p0, int offset_floats) {
    float* d = nullptr;
    int *c1, *c2, *n1, *n2, *pos;
    CK(cudaMalloc(&d, (h.size() + 8) * sizeof(float)));
    CK(cudaMemcpy(d + offset_floats, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&c1, (size_t) T * QSA_MAXSEL * sizeof(int)));
    CK(cudaMalloc(&c2, (size_t) T * QSA_MAXSEL * sizeof(int)));
    CK(cudaMalloc(&n1, T * sizeof(int)));
    CK(cudaMalloc(&n2, T * sizeof(int)));
    CK(cudaMalloc(&pos, sizeof(int)));
    CK(cudaMemcpy(pos, &p0, sizeof(int), cudaMemcpyHostToDevice));
    for (int card = 0; card < NCARD; ++card) {
        CK(cudaMemset(c1, 0xee, (size_t) T * QSA_MAXSEL * sizeof(int)));
        CK(cudaMemset(c2, 0xee, (size_t) T * QSA_MAXSEL * sizeof(int)));
        k_idx_select<<<T, QSA_SEL_THREADS>>>(d + offset_floats, c1, n1, max_pools, pos, card, LaneRows{});
        k_idx_select_v2<<<T, QSA_SEL_THREADS>>>(d + offset_floats, c2, n2, max_pools, pos, card, LaneRows{});
        CK(cudaDeviceSynchronize());
        std::vector<int> a((size_t) T * QSA_MAXSEL), b(a.size()), na(T), nb(T);
        CK(cudaMemcpy(a.data(), c1, a.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b.data(), c2, b.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(na.data(), n1, T * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(nb.data(), n2, T * 4, cudaMemcpyDeviceToHost));
        const bool ok = same_cells(a, b, na, nb, T);
        std::printf("select %-28s card %d: %s (row 0: %d cells)\n", name, card, ok ? "same" : "DIFFERENT", na[0]);
        fails += !ok;
    }
    cudaFree(d); cudaFree(c1); cudaFree(c2); cudaFree(n1); cudaFree(n2); cudaFree(pos);
}

int main() {
    std::mt19937 rng(1216);
    std::uniform_real_distribution<float> U(0.f, 4.f);
    // ---- select ----
    for (int p0 : {2051, 2100, 4096 * 4 + 3, 100003, 262143 * 4 + 2, 1048575 - 16}) {
        const int T = 5, max_pools = 1048576 / 4;
        const int nvmax = (p0 + T) / QSA_POOL;
        if (nvmax > max_pools) continue;
        std::vector<float> h((size_t) T * max_pools, 0.f);
        for (auto& v : h) v = U(rng);
        char nm[64];
        std::snprintf(nm, sizeof nm, "random p=%d", p0);
        test_select(nm, h, max_pools, T, p0, 0);
        for (auto& v : h) v = (float) (int) (U(rng) * 2.f) * 0.25f;   // a handful of values: ties everywhere
        std::snprintf(nm, sizeof nm, "ties p=%d", p0);
        test_select(nm, h, max_pools, T, p0, 0);
        for (size_t i = 0; i < h.size(); ++i) h[i] = (rng() % 50 == 0) ? U(rng) : 0.f;   // mostly zero (relu)
        std::snprintf(nm, sizeof nm, "sparse p=%d", p0);
        test_select(nm, h, max_pools, T, p0, 0);
        for (auto& v : h) v = U(rng);
        std::snprintf(nm, sizeof nm, "misaligned p=%d", p0);
        test_select(nm, h, max_pools, T, p0, 1);
    }
    {   // all equal: every visible block ties
        const int T = 3, max_pools = 65536, p0 = 200000;
        std::vector<float> h((size_t) T * max_pools, 1.5f);
        test_select("all equal p=200000", h, max_pools, T, p0, 0);
    }
    // ---- score ----
    {
        const int max_pools = 1048576 / 4, n_pages = max_pools / KVP_BLOCKS + 2;
        const size_t page = (size_t) KVP_BLOCKS * 128 + 96;   // halves; pooled keys at the start of a page
        std::vector<uint16_t> hk((size_t) n_pages * page);
        for (auto& v : hk) v = __half_as_ushort(__float2half(U(rng) - 2.f));
        std::vector<int> pt(n_pages), pt2(n_pages);
        for (int i = 0; i < n_pages; ++i) pt[i] = i, pt2[i] = i;
        std::shuffle(pt.begin(), pt.end(), rng);
        std::shuffle(pt2.begin(), pt2.end(), rng);
        uint16_t* dk; int *dpt, *dpt2; float *q, *s1, *s2; int* pos;
        CK(cudaMalloc(&dk, hk.size() * 2));
        CK(cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dpt, n_pages * 4)); CK(cudaMalloc(&dpt2, n_pages * 4));
        CK(cudaMemcpy(dpt, pt.data(), n_pages * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dpt2, pt2.data(), n_pages * 4, cudaMemcpyHostToDevice));
        std::vector<float> hq((size_t) MAXT * 512);
        for (auto& v : hq) v = U(rng) - 2.f;
        CK(cudaMalloc(&q, hq.size() * 4));
        CK(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&s1, (size_t) MAXT * max_pools * 4)); CK(cudaMalloc(&s2, (size_t) MAXT * max_pools * 4));
        CK(cudaMalloc(&pos, 4));
        KvPages g; g.pt = dpt; g.page = page; g.rows = kvp_rows(0); g.q8 = 1;
        const __half* pl = reinterpret_cast<const __half*>(dk);
        for (int p0 : {2050, 50001, 1048575 - 17})
            for (int T : {1, 2, 5, 8, 9, 16}) {
                CK(cudaMemcpy(pos, &p0, 4, cudaMemcpyHostToDevice));
                CK(cudaMemset(s1, 0, (size_t) MAXT * max_pools * 4)); CK(cudaMemset(s2, 0, (size_t) MAXT * max_pools * 4));
                k_idx_score<<<dim3((max_pools + 255) / 256, T), 256>>>(q, pl, g, s1, max_pools, pos, LaneRows{});
                if (T <= 8) k_idx_score_rows<8><<<(max_pools + 255) / 256, 256>>>(q, pl, g, s2, max_pools, pos, LaneRows{}, T);
                else k_idx_score_rows<MAXT><<<(max_pools + 255) / 256, 256>>>(q, pl, g, s2, max_pools, pos, LaneRows{}, T);
                CK(cudaDeviceSynchronize());
                std::vector<uint32_t> a((size_t) T * max_pools), b(a.size());
                CK(cudaMemcpy(a.data(), s1, a.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(b.data(), s2, b.size() * 4, cudaMemcpyDeviceToHost));
                const bool ok = a == b;
                std::printf("score p=%-8d T=%-2d: %s\n", p0, T, ok ? "bit-identical" : "DIFFERENT");
                fails += !ok;
            }
        {   // lanes: rows 0..2 on one page table at their own positions, rows 3..4 on another
            const int T = 5;
            int hp[T] = {300000, 300001, 300002, 9000, 9001};
            int* dpos; CK(cudaMalloc(&dpos, T * 4)); CK(cudaMemcpy(dpos, hp, T * 4, cudaMemcpyHostToDevice));
            const int* posp[T]; const int* ptp[T];
            for (int t = 0; t < T; ++t) posp[t] = dpos + t, ptp[t] = t < 3 ? dpt : dpt2;
            const int** dposp; const int** dptp;
            CK(cudaMalloc(&dposp, sizeof posp)); CK(cudaMalloc(&dptp, sizeof ptp));
            CK(cudaMemcpy(dposp, posp, sizeof posp, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dptp, ptp, sizeof ptp, cudaMemcpyHostToDevice));
            LaneRows lr; lr.pos = dposp; lr.pt = dptp;
            CK(cudaMemset(s1, 0, (size_t) MAXT * max_pools * 4)); CK(cudaMemset(s2, 0, (size_t) MAXT * max_pools * 4));
            k_idx_score<<<dim3((max_pools + 255) / 256, T), 256>>>(q, pl, g, s1, max_pools, nullptr, lr);
            k_idx_score_rows<8><<<(max_pools + 255) / 256, 256>>>(q, pl, g, s2, max_pools, nullptr, lr, T);
            CK(cudaDeviceSynchronize());
            std::vector<uint32_t> a((size_t) T * max_pools), b(a.size());
            CK(cudaMemcpy(a.data(), s1, a.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(), s2, b.size() * 4, cudaMemcpyDeviceToHost));
            std::printf("score lanes (2 page tables): %s\n", a == b ? "bit-identical" : "DIFFERENT");
            fails += a != b;
        }
        // ---- timing at 1M, T = 5 (a verify window), card 0 ----
        {
            const int T = 5, p0 = 1048575 - 8;
            int *c, *n;
            CK(cudaMalloc(&c, (size_t) T * QSA_MAXSEL * 4)); CK(cudaMalloc(&n, T * 4));
            CK(cudaMemcpy(pos, &p0, 4, cudaMemcpyHostToDevice));
            cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
            auto timeit = [&](const char* nm, auto&& f) {
                for (int i = 0; i < 3; ++i) f();
                CK(cudaEventRecord(e0));
                for (int i = 0; i < 20; ++i) f();
                CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
                float ms = 0.f; CK(cudaEventElapsedTime(&ms, e0, e1));
                std::printf("time %-34s %.3f ms a call\n", nm, ms / 20.f);
            };
            timeit("k_idx_score (T=5, 1M)", [&] { k_idx_score<<<dim3((max_pools + 255) / 256, T), 256>>>(q, pl, g, s1, max_pools, pos, LaneRows{}); });
            timeit("k_idx_score_rows (T=5, 1M)", [&] { k_idx_score_rows<8><<<(max_pools + 255) / 256, 256>>>(q, pl, g, s1, max_pools, pos, LaneRows{}, T); });
            timeit("k_idx_select (T=5, 1M)", [&] { k_idx_select<<<T, QSA_SEL_THREADS>>>(s1, c, n, max_pools, pos, 0, LaneRows{}); });
            timeit("k_idx_select_v2 (T=5, 1M)", [&] { k_idx_select_v2<<<T, QSA_SEL_THREADS>>>(s1, c, n, max_pools, pos, 0, LaneRows{}); });
            timeit("k_idx_select (T=1, 1M)", [&] { k_idx_select<<<1, QSA_SEL_THREADS>>>(s1, c, n, max_pools, pos, 0, LaneRows{}); });
            timeit("k_idx_select_v2 (T=1, 1M)", [&] { k_idx_select_v2<<<1, QSA_SEL_THREADS>>>(s1, c, n, max_pools, pos, 0, LaneRows{}); });
        }
    }
    std::printf(fails ? "FAILED: %d differences\n" : "all equal\n", fails);
    return fails ? 1 : 0;
}
