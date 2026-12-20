# Windows 11 Radeon 680M experiment

The Windows workflow builds one gfx1035 Qwen4 Lite engine with optional PEFT using the fork's Windows HIP packager. The same executable runs plain when no adapters are loaded. It is an experimental build for this APU. Compilation does not establish memory fit, speed, accuracy or driver compatibility.

## Build

Use a Windows x64 machine with Python 3.12, Visual Studio 2022 C++ Build Tools, CMake and Ninja. Run from the repository root in Command Prompt. The existing build script uses a private environment and AMD TheRock wheels.

```bat
set STRATA_HIP_ARCHS=gfx1035
set STRATA_NO_VISION=1
set STRATA_NO_SPLIT=1
set STRATA_CMAKE_EXTRA=-DSTRATA_EXPERIMENTAL_GFX1035=ON -DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_PEFT_LORA=ON
set CMAKE_BUILD_PARALLEL_LEVEL=3
call terminal\tools\hip\build_windows.bat
```

Use a fresh build directory. The output is dist/strata-windows-x64-hip.zip. Retain the full DLL, kpack, library and license hierarchy. Confirm that strata-device.exe --list-devices reports gfx1035, wave32, with no rejection. Never substitute a different architecture.

## Model preparation

For a numbered three-file ggml-org Qwen4-35B-A3B Q4_K_M model with an empty first tensor directory, use the first file with --combine-shards when invoking terminal/tools/qwen4_split_gguf.py. This reads corresponding parts in order, checks numbering, counts and duplicate names, splits the fused projections and keeps the PLE table outside the trunk. Pass the second original file as --ple-gguf for this particular model. Verify the full source digests before conversion. Use iq_pack.py --compat-bf16 to build the expert index and tokenizer from the trunk. Other quantizations can place the table elsewhere.

Check the converter with python terminal/tools/test_qwen4_arkaitex_shards.py. Test real hardware independently using the base and adapter comparison procedure in terminal/mol/NATIVE_STRATA.md.
