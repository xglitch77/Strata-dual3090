p='src/engine/src/split/src/model.cpp'; t=open(p,encoding='utf-8').read()
a='''    float* f32(const Tensor& t, size_t n) {
        if (t.type != T_F32) throw std::runtime_error(t.name + " is not F32");'''
b='''    float* f32(const Tensor& t, size_t n) {
        if (t.type == T_F16 || t.type == T_BF16) {   // reb-dual3090: Unsloth's Qwen4 keeps ple_conv1d in F16
            const size_t cnt = (size_t) t.nbytes / 2;
            if (cnt != n)
                throw std::runtime_error(t.name + " holds " + std::to_string(cnt) + " values, not the " + std::to_string(n) + " the window reads it at");
            std::vector<float> h(cnt);
            const uint16_t* s = (const uint16_t*) t.data;
            for (size_t i = 0; i < cnt; ++i) {
                if (t.type == T_F16) h[i] = f16_to_f32(s[i]);
                else { const uint32_t u = (uint32_t) s[i] << 16; std::memcpy(&h[i], &u, 4); }
            }
            return put<float>(h.data(), h.size() * 4);
        }
        if (t.type != T_F32) throw std::runtime_error(t.name + " is not F32");'''
assert t.count(a)==1; t=t.replace(a,b)
open(p,'w',encoding='utf-8',newline='').write(t); print('ok')
