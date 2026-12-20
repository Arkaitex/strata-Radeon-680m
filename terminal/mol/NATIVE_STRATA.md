# Native Strata MoL — experimental Qwen4 integration

**Status:** Experimental. The gfx1035 workflow compiles both engine configurations without a GPU. Hardware inference remains unverified. Do not interpret this as a supported release. The existing llama.cpp gateway remains available, especially on the Windows 680M.

The native implementation adapts [upstream Strata PR #9310](https://github.com/Niko1221/Strata/pull/9310): per-request named PEFT stacks, QSA/GDN/router/shared-expert hooks, GPU-side scales and mixture-keyed state. Arkaitex adds an explicit experimental HIP port, logical 32-lane shuffle reductions, hipBLAS selection, strict tensor checks, request limits and native gateway wiring. Upstream CUDA validation was on RTX 3090, not Radeon. Only q4_lite, one GPU, no batch/looped adapter/pipeline windows in this experiment. Native adapters start disabled. The gate is OFF by default.

## Build

On Linux with a genuinely supported HIP compiler/runtime for gfx1035, run:

```sh
git switch arkaitex/mixture-of-loras
bash tools/arkaitex_680m/build-mol-linux-680m.sh
```

This is a separate build directory, without modifying drivers. For supported NVIDIA hardware, configure a q4_lite CUDA build with `-DSTRATA_ENABLE_PEFT_LORA=ON`. Do not use the Titan X Pascal with an Ampere-only kernel path. The Windows Radeon 680M should continue with llama.cpp Vulkan unless native HIP becomes available and passes parity.

## Use the desktop starter downloads

Use a trusted LoRA-Starter.json from the installed desktop and its three downloaded files in the adapters folder. Copy both to the HIP host if needed. Verify that the clean Qwen4-35B-A3B base matches the pinned base shard hashes before proceeding. The converter verifies the three adapter hashes against the provided profile. It does not read or authenticate the base model. Keep profiles under your control.

With Python, NumPy and safetensors installed, start from a working native config and run from the repository root.

```sh
python terminal/mol/prepare_native.py --starter-profile LoRA-Starter.json --pack adapters --config base.json --out native-run
python terminal/serve/server.py --engine strata --config native-run/strata-mol.json --host 127.0.0.1 --port 8080
```

Set STRATA_API_KEY in the server environment first. Use a random secret of at least 32 characters. Select Strata + LoRA mix on the desktop, use port 8080, enter the secret and open native-run/mol.local.json. The desktop connects directly to the loopback server. No Node gateway is necessary in this mode. The starter permits two groups at a time with a total scale cap of 1.25. For plain Strata, use the original base.json without adapters and choose Strata. Stop the separately managed process when done.

For an independent CPU check on Linux with a C++ compiler supporting _Float16, run `python terminal/mol/host_weights.py adapters/*.gguf`. The three starter files yielded 186 matching projection pairs after FP16 packing. This checks the loader up to device allocation. GPU kernels and numerical parity still need a device test.

## Use the existing expert pack

Unzip the download kit, run DOWNLOAD_ALL, and preserve its adapters/download-lock.json. Install Python 3.9+ with numpy and safetensors, and Node 20+. Make a working **clean base** native Strata GGUF config first (not a merged Cyber or Pi checkpoint, not the separate standalone .strata engine). Choose adapters by ID; the helper validates locked file hashes and base identity declarations, converts supported GGUF tensors back to HF PEFT layout, and refuses partial/unsupported adapters. Conversion assumes standard qwen4exp GGUF order, not a model-specific custom transform. The full base revision must still be independently verified; a matching model name is not proof.

```sh
python -m pip install numpy safetensors
python terminal/mol/prepare_native.py --pack /path/to/expert-pack --config /path/to/existing-native-strata.json --out /path/to/mol-run --adapters harness-pi
```

For a GGUF candidate, use e.g. atomic-pi instead. They are not individually verified on this engine; a conversion refusal is intentional. GGUF output/head, routed-expert, rank-3 or custom recurrence adapters are not supported by this converter. Standard PEFT must contain only supported projections. Select different conflict groups when adding more. The current converter and loader support rank <=256, up to 16 resident adapters and scale 0–1.5. The expert pack defaults to one specialist. Use `--max-active 2` for compatible pairs. A 512 MiB per-adapter source size cap is intentional for the first experiment. Converted output is FP32 safetensors, resident A/B are FP16.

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
