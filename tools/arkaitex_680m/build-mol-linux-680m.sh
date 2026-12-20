#!/usr/bin/env bash
# Keep experimental LoRA build separate from the existing performance build.
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
[[ "$(uname -s)" == Linux ]] || { echo "Native gfx1035 HIP experiment requires Linux; use llama.cpp Vulkan on Windows." >&2; exit 2; }
[[ ! -v HSA_OVERRIDE_GFX_VERSION ]] || { echo "Unset HSA_OVERRIDE_GFX_VERSION; native gfx1035 required." >&2; exit 2; }
for tool in python3 cmake ninja hipcc rocminfo; do command -v "$tool" >/dev/null || { echo "Missing $tool" >&2; exit 2; }; done
python3 "$root/tools/arkaitex_680m/preflight.py" --require-hip
cmake -S "$root/engine" -B "$root/build-680m-mol" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF \
  -DSTRATA_EXPERIMENTAL_GFX1035=ON -DCMAKE_HIP_ARCHITECTURES=gfx1035 \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_BUILD_TESTS=ON -DSTRATA_ENABLE_PEFT_LORA=ON
cmake --build "$root/build-680m-mol" --target strata -j2
echo "Compile complete. Real-model LoRA correctness and speed are not established."
