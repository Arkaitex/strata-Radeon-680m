# Native Strata MoL — experimental Qwen4 integration

**Status:** Source integration committed. No native GPU build or real Radeon/Qwen4 inference was run here. Do not interpret this as a supported release. The existing llama.cpp gateway remains available, especially on the Windows 680M.

The native implementation adapts [upstream Strata PR #9310](https://github.com/Niko1221/Strata/pull/9310): per-request named PEFT stacks, QSA/GDN/router/shared-expert hooks, GPU-side scales and mixture-keyed state. Arkaitex adds an explicit experimental HIP port, logical 32-lane shuffle reductions, hipBLAS selection, strict tensor checks, request limits and native gateway wiring. Upstream CUDA validation was on RTX 3090, not Radeon. Only q4_lite, one GPU, no batch/looped adapter/pipeline windows in this experiment. Native adapters start disabled. The gate is OFF by default.

## Build

On Linux with a genuinely supported HIP compiler/runtime for gfx1035, run:

```sh
git switch arkaitex/mixture-of-loras
bash tools/arkaitex_680m/build-mol-linux-680m.sh
```

This is a separate build directory, without modifying drivers. For supported NVIDIA hardware, configure a q4_lite CUDA build with `-DSTRATA_ENABLE_PEFT_LORA=ON`. Do not use the Titan X Pascal with an Ampere-only kernel path. The Windows Radeon 680M should continue with llama.cpp Vulkan unless native HIP becomes available and passes parity.

## Use the existing expert pack

Unzip the download kit, run DOWNLOAD_ALL, and preserve its adapters/download-lock.json. Install Python 3.9+ with numpy and safetensors, and Node 20+. Make a working **clean base** native Strata GGUF config first (not a merged Cyber or Pi checkpoint, not the separate standalone .strata engine). Choose adapters by ID; the helper validates locked file hashes and base identity declarations, converts supported GGUF tensors back to HF PEFT layout, and refuses partial/unsupported adapters. Conversion assumes standard qwen4exp GGUF order, not a model-specific custom transform. The full base revision must still be independently verified; a matching model name is not proof.

```sh
python -m pip install numpy safetensors
python terminal/mol/prepare_native.py --pack /path/to/expert-pack --config /path/to/existing-native-strata.json --out /path/to/mol-run --adapters harness-pi
```

For a GGUF candidate, use e.g. atomic-pi or elia instead. They are not individually verified on this engine; a conversion refusal is intentional. GGUF output/head, routed-expert, rank-3 or custom recurrence adapters are not supported by this converter. Standard PEFT must contain only supported projections. Select different conflict groups when adding more. The current converter and loader support rank <=256, up to 16 resident adapters and scale 0–1.5. The gateway starts at one active specialist per request. A 512 MiB per-adapter source size cap is intentional for the first experiment. Converted output is FP32 safetensors, resident A/B are FP16.

Start the native server with the new config, ensuring its engine executable points at the opt-in native build and not the packaged binary:

```sh
python terminal/serve/server.py --engine strata --config /path/to/mol-run/strata-mol.json --port 8080
node terminal/mol/gateway.mjs /path/to/mol-run/mol.local.json
```

Set MOL_API_KEY (random secret >=16 chars) for gateway, MOL_UPSTREAM_KEY if the backend has an API key. Both listen locally; use TaskChat base URL http://127.0.0.1:8081/v1 and the gateway key. Inventory verifies loaded names, not cryptographic file identity at runtime; generated config and the pack lock validate initial files, so keep the backend private and do not swap adapter paths. The gateway selects named scales and explicitly sends none for unmatched tasks. No silent fallback on native inventory failure. Initial native gateway only handles text OpenAI chat; tool call schemas are supported by the normal chat endpoint, server-side MCP and image content are refused.

## Tests and acceptance

```sh
node --test terminal/mol/router.test.mjs terminal/mol/native.test.mjs terminal/mol/gateway.test.mjs
python -m unittest discover -s terminal/mol -p 'test_gguf_to_peft.py' -v
```

Three synthetic converter tests passed on a CPU, and eight pure JS native routing assertions passed. GPU compile/runtime, full repository tests, and real downloaded adapters were not run here. The actual adapter weights were not available. For live smoke testing, run the same native build first without adapters and record a baseline, then restart with two compatible adapters:

```sh
python terminal/mol/validate_live.py baseline --file baseline.json --base-id YOUR_VERIFIED_PACK_AND_CONFIG_HASH
python terminal/mol/validate_live.py check --file baseline.json --base-id YOUR_VERIFIED_PACK_AND_CONFIG_HASH --a harness-pi --b decision
```

Compare base → A → B → A+B → A → base on deterministic prompts. Then compare actual logits/numerical parity, cache isolation including disk spill and MTP on/off, model quality on held-out tasks, memory pressure, prompt speed and decode speed. Do not enable a candidate by default before hardware checks. No speed or intelligence gain claimed.

## Training later

Train each standard PEFT adapter against the exact original checkpoint, evaluate separately, lock the model revision and use dedicated held-out benchmarks. Do not train automatically on unverified agent outputs. Keep the specialist library independent of the base model. Recurrent adapters need their own runtime.
