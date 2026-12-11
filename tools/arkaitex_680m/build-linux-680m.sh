#!/usr/bin/env bash
# Experimental gfx1035 build only; no driver changes or device spoofing.
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
[[ "$(uname -s)" == Linux ]] || { echo "Linux HIP required; on Windows start with Vulkan." >&2; exit 2; }
[[ ! -v HSA_OVERRIDE_GFX_VERSION ]] || { echo "Unset HSA_OVERRIDE_GFX_VERSION; native gfx1035 required." >&2; exit 2; }
for tool in python3 cmake ninja hipcc rocminfo; do command -v "$tool" >/dev/null || { echo "Missing $tool" >&2; exit 2; }; done
python3 "$root/tools/arkaitex_680m/preflight.py" --require-hip
cmake -S "$root/engine" -B "$root/build-680m" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF \
  -DSTRATA_EXPERIMENTAL_GFX1035=ON -DCMAKE_HIP_ARCHITECTURES=gfx1035 \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_BUILD_TESTS=ON
cmake --build "$root/build-680m" --target strata -j2
echo "HIP compile complete. Qwen4 model execution/speed still need GPU testing."
