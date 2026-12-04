p='src/engine/src/split/src/model.cpp'; t=open(p,encoding='utf-8').read()
a='''    DW dense(DW w) {
        if (w.type != T_Q8_0) return w;'''
b='''    DW dense(DW w) {
        if ((w.type == T_BF16 || w.type == T_F16) && w.n_in % 32 == 0) {
            // reb-dual3090: Unsloth's Qwen4 keeps ple_key / ple_value in BF16; the prompt path reads dense matrices only in the
            // split Q8_0 layout, so they become int8 + f16 scales per 32 values (ggml's Q8_0 rounding), as q8split_bf16
            const size_t n = (size_t) w.n_out * w.n_in, bytes = n * 2;
            std::vector<uint16_t> h(n);
            ck(cudaMemcpy(h.data(), w.p, bytes, cudaMemcpyDeviceToHost), "dense: download");
            if (store) store->free_dev(c.dev, w.p, bytes);
            else ck(cudaFree(w.p), "dense: free");
            if (track) track->erase(std::remove(track->begin(), track->end(), (void*) w.p), track->end());
            c.bytes -= bytes;
            if (w.type == T_F16)
                for (auto& v : h) { const float f = f16_to_f32(v); uint32_t u; std::memcpy(&u, &f, 4); v = (uint16_t) ((u + 0x7FFF + ((u >> 16) & 1)) >> 16); }
            w.p = nullptr;
            w.type = T_Q8_0;
            w.row_bytes = (size_t) w.n_in / 32 * 34;
            w.s = q8split_bf16(h.data(), n);
            return w;
        }
        if (w.type != T_Q8_0) return w;'''
assert t.count(a)==1; t=t.replace(a,b)
open(p,'w',encoding='utf-8',newline='').write(t); print('ok')
