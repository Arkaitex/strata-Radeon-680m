# UNA device bridge (V14 research)

Standalone, opt-in research scaffold mirrored from Taskchat-Studio commit 7b4bf808320532e8c0d8f22a8c233fcbe30c697b. No live sampler hooks, CMake defaults, PLE tables, model loading, or production behavior are changed.

The host layout and patch contract was compiled with g++ -std=c++17 -Wall -Wextra -Werror and its standalone checks passed. CUDA/HIP source and optional GPU smoke are uncompiled and unmeasured in the development environment. Do not enable them on real inference until parity, stream ownership and sampler ordering are validated.

Reproduce host test from this directory:

    g++ -std=c++17 -Wall -Wextra -Werror test_una_byte_layout.cpp -o una_layout_check
    ./una_layout_check

On supported hardware/toolchain only:

    nvcc -std=c++17 -O3 test_una_byte_device.cu -o una_gpu_check
    ./una_gpu_check

Or use hipcc with the appropriate target. Device tensors and CSR contents must be validated by the caller at installation. The device kernel expects already pooled memory and exact FP32 weights. No CPU round-trip, no speculative/MTP activation, no fallback to stale adapter state. Apply to raw logits before existing penalties, masks and truncation, and keep all buffers alive until stream synchronization.

Full release prerequisites: exact model/tokenizer bindings, native loader and request-local n-gram state, real pretrained model validation, CUDA/HIP compile and parity, latency benchmarking and explicit promotion. Python/Rust research and complete measured results live in https://github.com/Arkaitex/Taskchat-Studio/tree/research/universal-neural-adaptation/research/universal_neural_adaptation.
