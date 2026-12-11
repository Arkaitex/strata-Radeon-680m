// Portable CPU-side guard regression. No AMD GPU or HIP compiler required.
// Preserves upstream MIT licence. Do not infer real gfx1035 GPU support.
#include <strata/hip_uma_guard.hpp>
#include <cassert>
int main() {
    using strata::hip_uma::compute_dispatch_guard;
    const auto linux680 = compute_dispatch_guard("gfx1035", 12, true, false);
    assert(linux680.max_prefill_chunk == 512);
    assert(linux680.visit_flush_stride == 8);
    assert(linux680.max_persistent_blocks > 0);
    const auto win680 = compute_dispatch_guard("gfx1035", 12, true, true);
    assert(win680.max_prefill_chunk == 256);
    assert(win680.visit_flush_stride == 8);
    // This experimental APU path does not alter the existing RDNA2 baseline.
    const auto rdna2 = compute_dispatch_guard("gfx1030", 12, false, false);
    assert(rdna2.max_prefill_chunk == 1024);
    assert(rdna2.visit_flush_stride == 16);
    const auto integrated780 = compute_dispatch_guard("gfx1103", 12, true, false);
    assert(integrated780.max_prefill_chunk == 512);
    assert(integrated780.visit_flush_stride == 8);
    return 0;
}
