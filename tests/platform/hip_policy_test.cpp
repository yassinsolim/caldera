// The HIP runtime decisions of basalt/gpu/hip_policy.hpp, at the runtime versions reported in the field. No GPU.
#include "basalt/gpu/hip_policy.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <initializer_list>

using namespace basalt::gpu;

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL %s\n", what); ++fails; }
}
constexpr int hip(int major, int minor, int patch) { return major * 10000000 + minor * 100000 + patch; }

// What the Windows runtime still holds after blocks of `mib` were allocated and freed in turn, under a cache of `limit`
// MiB: the rules of ResourceCache::addGpuMemory and findGpuMemory (ROCm clr, rocclr/device/pal/palresource.cpp).
int64_t kept_after(std::initializer_list<int64_t> mib, int64_t limit) {
    std::deque<int64_t> cache;   // newest first
    int64_t held = 0;
    for (const int64_t want : mib) {
        int64_t block = want;
        if (want < limit)
            for (auto it = cache.begin(); it != cache.end(); ++it)
                if (want <= *it && want > *it / 2) {
                    block = *it;
                    held -= block;
                    cache.erase(it);
                    break;
                }
        if (block >= limit) continue;   // freed to the system
        while (held + block > limit) { held -= cache.back(); cache.pop_back(); }
        cache.push_front(block);
        held += block;
    }
    return held;
}
}  // namespace

int main() {
    // ROCm 7.1 and 7.2.4 fault on a mapped range; ROCm 10.2 ships HIP 7.17 and does not
    check(!hip_vmm_allowed(false, nullptr, hip(7, 1, 52801)), "HIP 7.1 uses flat allocations");
    check(!hip_vmm_allowed(false, nullptr, hip(7, 2, 53211)), "HIP 7.2 uses flat allocations");
    check(!hip_vmm_allowed(false, nullptr, hip(7, 13, 99999)), "the last patch before 7.14 uses flat allocations");
    check(hip_vmm_allowed(false, nullptr, hip(7, 14, 0)), "HIP 7.14 waits for the map");
    check(hip_vmm_allowed(false, nullptr, hip(7, 17, 26434)), "ROCm 10.2's HIP 7.17 keeps virtual memory");
    check(!hip_vmm_allowed(false, nullptr, 0), "an unknown runtime uses flat allocations");

    check(hip_vmm_allowed(false, "0", hip(7, 2, 53211)), "BASALT_DISABLE_VMM=0 uses it on an older runtime");
    check(!hip_vmm_allowed(false, "1", hip(7, 17, 26434)), "BASALT_DISABLE_VMM=1 turns it off on a newer one");
    check(!hip_vmm_allowed(false, "", hip(7, 2, 53211)), "an empty variable is an unset one");
    check(!hip_vmm_allowed(true, "0", hip(7, 17, 26434)), "never on Windows");

    // a 48 GB card and the read buffers of 0.55, 2.17 and 3.19 GiB its log named
    check(kept_after({563, 2222, 3267}, 48 * 1024 / 8) == 563 + 2222 + 3267, "the runtime's own limit keeps every read's buffers");
    const char* mib = hip_resource_cache_default(true, nullptr);
    check(mib != nullptr && kept_after({563, 2222, 3267}, std::atoll(mib)) == 0, "the engine's limit keeps none of them");
    check(mib != nullptr && kept_after({8, 8, 64}, std::atoll(mib)) == 72, "small blocks are still kept for reuse");
    check(hip_resource_cache_default(true, "4096") == nullptr, "the user's limit wins");
    check(hip_resource_cache_default(false, nullptr) == nullptr, "Linux has no such cache to bound");

    std::puts(fails == 0 ? "hip_policy_test: ok" : "hip_policy_test: failed");
    return fails == 0 ? 0 : 1;
}
