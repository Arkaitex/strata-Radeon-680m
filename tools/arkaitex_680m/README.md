# Arkaitex Strata × Qwen4-35B-A3B — Radeon 680M experiment

**Status:** experimental source patch committed to this Arkaitex fork. **Not yet run on the actual Radeon 680M; no measured speedup claimed.**

Upstream: [Niko1221/Strata](https://github.com/Niko1221/Strata) (MIT, preserve upstream LICENSE), inspected at commit `7db50583baa0cb355bcb156cd51651260c771546`. Do not present this overlay as an official Strata release.

## Why this exists

The mini PC is expected to have a Ryzen 6800-series processor, Radeon **680M** (`gfx1035`) and shared system RAM, likely 32 GB. Strata has Qwen4 support and RDNA2 dot-product kernels, but `gfx1035` is not in the accepted HIP build target list and neither Strata's installer nor its packaged engine officially supports it. The first task is **experimental bring-up**, not an assertion that it works or beats llama.cpp Vulkan. Source compile support does not mean that ROCm userspace and KFD can execute the kernels on this APU.

The upstream Qwen4-35B-A3B model is approximately **35B trunk parameters + 20B PLE table + 2B MTP**, with 3B active trunk parameters. The native full-context 1M window is **not** a feasible default for a 32 GB machine. Start small. Strata Compact is ~11.49 GB model pack, Balanced ~22.64 GB. A smaller/altered pack may change quality, so use the *same exact pack* in each speed comparison. The 20B n-gram table should remain on SSD unless the intended pack documents otherwise.

## This GitHub fork

The fork is **https://github.com/Arkaitex/strata-Radeon-680m**. The original Strata MIT licence and entire engine history remain intact. The first changes are isolated on the `arkaitex/qwen4-680m` branch and reviewed in a draft PR; upstream `main` remains unmodified.

Fetch this experiment without overwriting your main branch:

```bash
git clone https://github.com/Arkaitex/strata-Radeon-680m.git
cd strata-Radeon-680m
git switch arkaitex/qwen4-680m
```

Do not execute the old `fork-strata.sh` script: you have already created the fork. `tools/arkaitex_680m/prepare_fork.py` is retained only as a provenance and patch-reproduction helper for a **clean upstream** checkout, not to be run against this patched branch.

## Source changes — first experimental increment

1. `engine/cmake/hip_backend.cmake`: explicit `-DSTRATA_EXPERIMENTAL_GFX1035=ON` opt-in accepts `gfx1035` as **unvalidated**. Default rejects it.
2. `engine/include/strata/hip_uma_guard.hpp`: limits `gfx1035` integrated prefill submission chunks to 512 on Linux / 256 on Windows, and flush stride to 8. This is a safety bring-up change, not a measured decode improvement. No changes to quantization, logits, reasoning or sampling.
3. `tools/arkaitex_680m/bench.py`: local loopback streaming benchmark preserving reasoning `high` by default. Captures engine-reported decode t/s, TTFT, fixed synthetic output hashes structured-JSON validity, and a tool-call schema check. Refuses to rank candidates if the model/pack/suite differs, timings are missing, or greedy outputs change. It **never auto-applies performance profiles**.

These changes do not include a Vulkan backend. Without a working ROCm/KFD HIP runtime for `gfx1035`, this fork remains an experiment; use llama.cpp Vulkan as the runnable baseline.

## Verify on the mini PC (only after a working HIP toolchain is confirmed)

```bash
cmake -S engine -B build-680m -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF \
  -DSTRATA_EXPERIMENTAL_GFX1035=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1035
cmake --build build-680m --target strata -j2
ctest --test-dir build-680m --output-on-failure
```

If ROCm reports an unsupported ISA or there is no HIP device, stop: **do not** spoof architecture IDs, force driver settings, or disable device/kernel protection. The appropriate next step is a documented Vulkan backend or targeted userspace/driver support—not pretending `gfx1030` has the same runtime contract as `gfx1035`.

## Benchmarks and quality guard

Run the same model pack/configuration on an existing local Strata server on port 8080. Run the source's own `tools/strata_bench.py` as well (its report includes prompt, decode and agent-turn timings).

```bash
python tools/arkaitex_680m/bench.py run --url http://127.0.0.1:8080 \
  --model strata --profile baseline --pack-sha256 YOUR_ACTUAL_64_CHARACTER_PACK_SHA256 --runs 3 --out baseline.json
# Restart with ONE explicitly chosen candidate switch (for example --spec 2 vs 4); repeat the same suite.
python tools/arkaitex_680m/bench.py run --url http://127.0.0.1:8080 \
  --model strata --profile candidate --pack-sha256 YOUR_ACTUAL_64_CHARACTER_PACK_SHA256 --runs 3 --out candidate.json
python tools/arkaitex_680m/bench.py compare baseline.json candidate.json
```

Before testing decode, collect **memory/RAM pressure, SSD reads, GPU resets, CPU threads, prompt throughput and real TaskChat agent success** separately. Do not optimize only `tok/s` while reducing coding quality. The strict hash comparison is a *conservative guard*, not a complete evaluation of model quality. It also refuses missing or duplicated test cases, checks each workload against a 10% maximum decode regression, and requires valid real engine timings; a high overall median alone cannot hide a slower coding workload. For agents, validate actual tool-call execution, retry, JSON schema and end-to-end job success with TaskChat.

Proposed A/B candidates after successful GPU bring-up: `--spec 0 / 2 / 4`, `STRATA_EXPERT_V2`, `STRATA_LFUSE`, `STRATA_Q8_PACKED`, `STRATA_Q6_PACKED`, `STRATA_PLE_BATCH`, pool worker count, hot-expert caching, SSD/PLE locality, and KV format. Start with **one switch at a time**. Some switches change rounding: compare the outputs and refuse changes until quality is measured. Existing 780M benchmark numbers are **not** 680M results. Shared UMA bandwidth and 32 GB of physical RAM are hard ceilings; no claims of a 2× speedup without a same-hardware result.

## Tests

```bash
python -m unittest discover -s tests -v
```

The patch's build-target acceptance and kernel compilation **cannot** be tested here without AMD HIP and a real `gfx1035` device. Existing tests validate the patch's opt-in contract and the benchmark comparator, not hardware speed.

## First optional decoder hot-path experiment (CPU PLE index)

Set `ARKAITEX_680M_PLE_FAST_INDEX=1` only in a candidate model run. The original cache is unchanged by default. For a power-of-two set count (e.g., 1,048,576 cached rows / 8 ways = 131,072 sets), the index calculation uses unsigned bitwise AND instead of integer modulo. Non-power-of-two caches always use modulo. The cache keys, bytes and replacement logic are unchanged; this can only affect host-side indexing cost, not GPU arithmetic or model weights. The portable synthetic test checks 65,536 keys across 17 different capacities, logs CPU-only ns/lookup, and does **not** establish faster Qwen4 decode. Compare actual engine and agent metrics before adopting.

## Read-only host audit and experimental Linux build

Your mini PC's Windows installation can run the audit without altering drivers:

\`\`\`powershell
py -3 tools/arkaitex_680m/preflight.py
\`\`\`

On Xubuntu or another supported Linux installation:

\`\`\`bash
python3 tools/arkaitex_680m/preflight.py
\`\`\`

The report contains only OS/CPU/memory totals, device-family detection, whether \`rocminfo\` reports the *actual* \`gfx1035\`, HIP compiler presence and whether \`vulkaninfo\` responds. It does **not** contain passwords, computer names, serials, user paths, API keys or IP addresses. If \`vulkaninfo\` is not installed, a false flag does **not** prove Vulkan is unavailable.

AMD's current [TheRock GPU matrix](https://github.com/ROCm/TheRock/blob/main/SUPPORTED_GPUS.md) lists \`gfx1035\` with Linux build/sanity/release readiness, and its [release matrix](https://github.com/ROCm/TheRock/blob/main/RELEASES.md) identifies the Radeon 680M target. That is more encouraging than older 680M ROCm compatibility reports, but **does not establish that our Strata kernels or your machine work**. TheRock also lists Windows development builds, while the conventional [Windows HIP SDK support matrix](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/shared/hipsdk/reference/system-requirements.html) omits 680M; our preflight therefore does not claim official Windows HIP support.

After manually installing a matching, functional ROCm HIP toolchain, Linux operators can attempt a guarded compile with:

\`\`\`bash
bash tools/arkaitex_680m/build-linux-680m.sh
\`\`\`

The helper **refuses** to build if the native \`gfx1035\` architecture is not visible through ROCm, if the HIP compiler is missing or if \`HSA_OVERRIDE_GFX_VERSION\` is present. It builds \`q4_lite\` into \`build-680m\` and does not install packages, change the kernel or enable remote ports. Passing compilation is not the same as successful GPU execution. Do not run this Linux helper on Windows.

## Cache-index experiment, observed scope

On one GitHub Ubuntu x86-64 CPU runner, the corrected dynamic-divisor microbenchmark showed about **2.81 ns/lookup** for the original modulo set index and **0.56 ns/lookup** for the opt-in masked index (17-capacity, 65,536-key equivalence test passed). This measures a tiny CPU indexing operation, not the full SSD lookup, and **not Qwen4 output tokens/sec**. The first benchmark accidentally let the compiler fold a constant divisor in both arms; those initial equivalent timings were rejected and the test was fixed before quoting the dynamic-divisor result.

Only use \`ARKAITEX_680M_PLE_FAST_INDEX=1\` in a deliberate A/B test, with a power-of-two number of cache sets. The default remains the byte-identical old path. Actual model-level decode and quality benchmarks remain unperformed.
