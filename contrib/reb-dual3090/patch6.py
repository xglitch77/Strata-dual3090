p='src/engine/src/split/src/model.cpp'; t=open(p,encoding='utf-8').read()
a='''    DW expert_cols(const Tensor& t, int b0, int b1, size_t& stride, const char** host_of = nullptr) {
        const TypeInfo ti = block32(t);'''
b='''    DW expert_cols(const Tensor& t, int b0, int b1, size_t& stride, const char** host_of = nullptr) {
        // reb-dual3090: a K-quant (256-value blocks, Q6_K) sliced where the card's 32-value range is whole blocks
        // (Qwen4's FF 512 on 2 cards: 256 each) takes those blocks as they are
        const TypeInfo tw = type_info(t.type);
        if (tw.block != 32 && tw.block % 32 == 0) {
            const int k = tw.block / 32;
            if (b0 % k || b1 % k)
                throw std::runtime_error(t.name + ": the card's columns [" + std::to_string(b0 * 32) + ", " + std::to_string(b1 * 32) + ") are not whole " +
                                         std::to_string(tw.block) + "-value blocks");
            b0 /= k, b1 /= k;
        }
        const TypeInfo ti = tw.block % 32 == 0 && tw.block != 32 ? tw : block32(t);'''
assert t.count(a)==1; t=t.replace(a,b)
a='''    DW cols(const Tensor& t, const std::vector<int>& blocks) {
        const TypeInfo ti = block32(t);'''
b='''    DW cols(const Tensor& t, const std::vector<int>& blocks_in) {
        // reb-dual3090: 256-value blocks when the 32-value block list is whole aligned blocks
        std::vector<int> blocks = blocks_in;
        const TypeInfo tw = type_info(t.type);
        if (tw.block != 32 && tw.block % 32 == 0) {
            const int k = tw.block / 32;
            if (blocks.size() % k) throw std::runtime_error(t.name + ": a column slice of " + std::to_string(blocks.size() * 32) + " values is not whole blocks");
            std::vector<int> v;
            for (size_t i = 0; i < blocks.size(); i += k) {
                if (blocks[i] % k) throw std::runtime_error(t.name + ": a column slice not on " + std::to_string(tw.block) + "-value blocks");
                for (int j = 1; j < k; ++j)
                    if (blocks[i + j] != blocks[i] + j) throw std::runtime_error(t.name + ": a column slice not on whole blocks");
                v.push_back(blocks[i] / k);
            }
            blocks = v;
        }
        const TypeInfo ti = tw.block % 32 == 0 && tw.block != 32 ? tw : block32(t);'''
assert t.count(a)==1; t=t.replace(a,b)
open(p,'w',encoding='utf-8',newline='').write(t); print('ok')
