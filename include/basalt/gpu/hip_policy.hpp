// include/basalt/gpu/hip_policy.hpp - what the engine decides from the HIP runtime it finds: no HIP call here, so the
// CPU tests cover it.
#pragma once

#include <cstring>

namespace basalt::gpu {

/// The first HIP runtime (hipRuntimeGetVersion's encoding: major * 10000000 + minor * 100000 + patch) whose Linux
/// virtual memory map waits for the kernel's page-table update.  Before it hipMemMap returns while the update may
/// still be running, and the first GPU write to the range can fault.
inline constexpr int kHipVmmWaitsForMap = 7 * 10000000 + 14 * 100000;

/// Whether the engine uses HIP's virtual memory management.  `disable_env` is BASALT_DISABLE_VMM (null: unset): "0"
/// uses it on any Linux runtime, any other non-empty value never does.  Unset, a Linux runtime older than
/// kHipVmmWaitsForMap (or of unknown version, 0) does not.  Windows never does: WDDM drivers report support and then
/// fail or stall on it.
inline bool hip_vmm_allowed(bool windows, const char* disable_env, int runtime_version) {
    if (windows) return false;
    if (disable_env != nullptr && disable_env[0] != '\0') return std::strcmp(disable_env, "0") == 0;
    return runtime_version >= kHipVmmWaitsForMap;
}

}  // namespace basalt::gpu
