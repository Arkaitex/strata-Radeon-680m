# Arkaitex Mixture of LoRAs (MoL)

Experimental opt-in mixture-of-LoRAs request router with two backend paths. **Native Strata/HIP integration is now available at source level** on this branch; see [Native Strata setup, compatibility and validation](NATIVE_STRATA.md). The native GPU build and real Qwen4 adapter inference are not yet verified. The llama.cpp path described below remains available with a compatible backend. Existing Strata launch defaults are unchanged. Neither path establishes a GPU speedup without benchmarking.

## How it works

One resident base model, a fixed administrator-configured adapter inventory, and deterministic task-level routing. The router reads the latest user message or an explicit `mol_task` hint. It ranks keyword matches, limits simultaneously active adapters (default two in the example), excludes conflicting groups and caps the sum of scales. Unmatched tasks select the original base model. All loaded adapter IDs are resolved against the backend inventory by exact path; every request sets each scale explicitly. The server never changes the global adapter scale or accepts client-supplied paths. No network lookup or language model is used for classification. It is not a learned router and cannot guarantee that an adapter improves an answer.

## Local setup

1. Install Node.js 20+ and a compatible llama.cpp server build. Download the **original** Qwen4-35B-A3B GGUF and an adapter whose tensor names and layout match it. Avoid applying an adapter twice to a checkpoint that already incorporates it.
2. Copy `terminal/mol/mol.example.json` to `mol.json`. Edit exact adapter paths; use the same spelling in the backend launch. Additional entries can be configured with `name`, `path`, `group`, `scale`, `enabled`, `tasks`, `keywords`. Only configure actual compatible files, including any disabled ones (the inventory must match).
3. Start a private, single-model backend. Example, substituting the real model filename and adapter paths:

```sh
llama-server -m /path/to/base.gguf --host 127.0.0.1 --port 8080 --lora Elia-Qwen4-35B-A3B-Decision-LoRA-f16.gguf --lora-init-without-apply --parallel 1 --no-cache-prompt --cache-ram 0 --ctx-checkpoints 0
```

Use a build whose help lists these options and which loads your chosen tensors without warnings. Repeat `--lora` for each configured adapter. Set an upstream API key if supported, and pass the same value as `MOL_UPSTREAM_KEY`. Do not enable backend local media files/private media URLs or publicly expose the backend.

4. Set `MOL_API_KEY` to a strong random secret (16 characters minimum; e.g. generate 32 random bytes using your password manager). On Windows PowerShell set `$env:MOL_API_KEY` and on Linux export the environment variable. Start:

```sh
node terminal/mol/gateway.mjs mol.json
```

5. Set the client's OpenAI base URL to `http://127.0.0.1:8081/v1` and its key to the value of `MOL_API_KEY`. The gateway forwards `/v1/models` and `/v1/chat/completions`, including streaming. No other upstream routes are exposed. `GET /health` reports gateway readiness, not current backend health. An optional extra request field `mol_task` selects an administrator-defined task (or `base`). The response header `X-Arkaitex-MoL` lists selected expert names. If the backend inventory is absent, changed or globally enabled, requests fail rather than silently running a different adapter.

## Candidate experts

| Candidate | Role | Integration status |
|---|---|---|
| [Elia](https://huggingface.co/Andrew-Cocchi/Elia-Qwen4-35B-A3B-GGUF) | tool calls / concise answers, published scale 0.6 | GGUF, fused qwen4exp layout; example only, not verified on Radeon |
| [Pi-adapted](https://huggingface.co/harness-hub/Qwen4-35B-A3B-pi-adapted) | coding agent | PEFT; needs a compatible conversion or backend and regression tests |
| [Decision](https://huggingface.co/colesmcintosh/Qwen4-35B-A3B-Decision) | typed decisions | PEFT; same lineage as Elia, avoid stacking with it |
| [Looped 2X](https://huggingface.co/SargeDev/Qwen4-35B-A3B-Looped-2X-adapter) | recurrent computation | custom recurrence plugin; **not** a drop-in additive LoRA |

These are research candidates, not certified quality improvements. Use a clean base model. Adapters from another model or tensor layout must not be mixed.

## Verification and native Strata roadmap

Run `node --test terminal/mol/*.test.mjs` (or `node --test terminal/mol/router.test.mjs terminal/mol/gateway.test.mjs` on Windows). Pure routing assertions were exercised in a JS runtime; Node HTTP tests and GPU tests are separate. No local full model, Radeon hardware or native Strata build was available during initial implementation.

The native source integration uses [Strata PR #9310](https://github.com/Niko1221/Strata/pull/9310), with an experimental HIP port and named-stack routing. See [native guide](NATIVE_STRATA.md) for the actual support boundaries. The earlier PR #3267 was a limited on/off stack proposal.

Remaining native runtime acceptance criteria: validate the GGUF adapter/base identity and tensor geometry, support independently scaled deltas on every required projection, allocate only bounded ranks, preserve no-adapter parity, and propagate a canonical mixture fingerprint (adapter file identity + scale + order + model revision) through prompt cache, recurrent state, batch slots, snapshots and MTP verification. Test HIP gfx1035/Radeon 680M and CUDA separately. Keep no-adapter path unchanged. Only enable cache reuse once A→B→base cross-contamination tests and speculative decoding parity pass. The gateway's cache-disabled policy is conservative and may increase prefill latency. Multiple resident adapters still consume RAM/VRAM, and heterogeneous selections may reduce batching efficiency.

Benchmark: compare base, each single adapter and each allowed pair on held-out coding/tool/decision tasks; report quality, prompt/decode speed, time to first token, peak memory and deterministic cache isolation. Require measured improvement before enabling an adapter by default; maintain the ability to disable or roll back any candidate. Do not treat keyword scores as quality measurements.
