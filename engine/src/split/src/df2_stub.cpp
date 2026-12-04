// reb-dual3090: DFlash2 left out of this strata-split build (-DSTRATA_SPLIT_DF2=OFF): the Bridge exists so sfnx links, and
// every load() says so; --draft mtp (the default) never reaches it.
#include "df2_bridge.hpp"

namespace fnx {
namespace df2 {
struct Bridge::Impl {};
Bridge::Bridge() = default;
Bridge::~Bridge() = default;
bool Bridge::load(const std::string&, int, int, const std::vector<int32_t>&, const void*, size_t, int, std::function<void(int, float*)>,
                  std::string& err) {
    err = "this strata-split was built without DFlash2 (-DSTRATA_SPLIT_DF2=OFF)";
    return false;
}
int Bridge::device() const { return 0; }
int Bridge::lanes() const { return 0; }
const std::vector<int>& Bridge::tap_layers() const { static const std::vector<int> none; return none; }
uint64_t Bridge::vram_bytes() const { return 0; }
void Bridge::tap(const float*, const float*, const float*, int, int, float*, int64_t, void*) {}
float* Bridge::landing(int) const { return nullptr; }
void* Bridge::stream(int) const { return nullptr; }
bool Bridge::context(int, const float*, int64_t, int64_t, std::string& err) { err = "no DFlash2"; return false; }
bool Bridge::launch(int, int, int64_t, int, std::string& err) { err = "no DFlash2"; return false; }
bool Bridge::finish(int, int32_t*, float*, std::string& err) { err = "no DFlash2"; return false; }
void Bridge::reset(int) {}
int64_t Bridge::ring_hi(int) const { return 0; }
void Bridge::set_max_drafts(int) {}
bool Bridge::prepare(std::string& err) { err = "no DFlash2"; return false; }
double Bridge::ms_gpu(int) const { return 0.0; }
long Bridge::rounds(int) const { return 0; }
}  // namespace df2
}  // namespace fnx
