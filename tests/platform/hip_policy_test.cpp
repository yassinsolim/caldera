// The HIP runtime decisions of basalt/gpu/hip_policy.hpp, at the runtime versions reported in the field. No GPU.
#include "basalt/gpu/hip_policy.hpp"

#include <cstdio>

using namespace basalt::gpu;

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL %s\n", what); ++fails; }
}
constexpr int hip(int major, int minor, int patch) { return major * 10000000 + minor * 100000 + patch; }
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

    std::puts(fails == 0 ? "hip_policy_test: ok" : "hip_policy_test: failed");
    return fails == 0 ? 0 : 1;
}
