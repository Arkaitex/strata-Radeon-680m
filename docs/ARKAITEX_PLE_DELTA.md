# Arkaitex Delta-PLE (experimental)

Qwen4-35B-A3B's PLE table is a learned embedding matrix, not a text database.
The q4_lite shape is 2048 hidden values / 16 hashed heads = 128 values per row.
This branch learns additive residuals for selected rows:

    effective_row[r] = frozen_PLE[r] + delta[r]

The original table and trunk never change. The binary AKPLE001 format
contains exact trunk/table and tokenizer SHA-256 identities, geometry,
hash constants, sorted row IDs, FP32 deltas and provenance. A later round
can load the previous residuals (against the same original base).
The default maximum is 262144 rows: approximately 135 MB of delta values
and row IDs before optimizer state. The full table remains on disk.

## Prototype workflow

1. Use a matching q4_lite trunk GGUF and standalone PLE GGUF from the
   same model. IQ4_NL, Q8_0, and BF16 are supported; mixed shards and
   other encodings fail closed. Inspect with:

       python terminal/tools/ple_delta.py inspect --trunk trunk.gguf --table ple.gguf

2. Use reviewed, licensed successful examples from TaskChat's existing
   training/validation export. Preserve project-group splits, exact
   tokenizer and assistant-only masks. Do not tokenize with a different
   vocabulary or train on held-out evaluations. Supply token ID/label
   pairs to the training function.

3. In a compatible, already-loaded differentiable Hugging Face Qwen4-MoE
   or Qwen4-Exp model, verify model provenance and tokenizer pairing.
   Call install_qwen4(model, identity, table_path, training_tokens,
   parent=previous_delta_or_None), then fit(model, layer, train,
   validation). The actual ngram_embedding lookup is replaced by a
   disk-backed gather plus compact trainable delta. All other parameters
   are frozen. Installation verifies the model's exact hash metadata and
   row indices on all supplied training sequences. The model must have
   its initial embedding materialized; meta/offloaded model loading and
   small-memory trunk training are not implemented by this prototype.
   Use a supported Transformers build; no automatic downloads or remote
   code execution. Export with layer.export(path, provenance), including
   dataset manifest hash, base checkpoint identity and training report.
   Do not call save_pretrained on the modified model.

4. Create a candidate table with:

       python terminal/tools/ple_delta.py materialize --trunk trunk.gguf --table ple.gguf --delta round1.pledelta --out ple-round1.gguf

   This copies the standalone GGUF and rewrites only the selected rows in
   the source encoding. The original remains immutable. Quantization can
   erase tiny updates; a no-op candidate is rejected and quantization
   error is reported. The per-row delta norm is capped by default to 25%
   of the original row norm. A new table needs approximately one table's
   worth of additional disk space. Atomic publication uses a hard link
   to a temporary file on the destination filesystem; that filesystem
   must support hard links.

5. Test by restarting Strata with the candidate as --ple-gguf. Start with
   fresh session/KV/recurrent/prompt/disk cache state and MTP disabled
   until separately checked. Never replace a live mapped table or reuse
   a previous model cache. Evaluate base, delta alone, LoRA alone and
   delta + LoRA on independent target/general tasks. Verify quality,
   latency, memory and quantization regression before promoting. A lower
   validation loss alone does not establish a better language model.

## Current scope

This is a real numerical row-delta training and export prototype, not a
text retrieval system and not yet an automatically deployed learning loop.
The PyTorch path is for an already-loaded compatible model. No real Qwen4
weights or GPU were available for this change. The initial 11 tests ran on
a CPU using synthetic tables and a frozen toy language model; table-header
inspection was mocked in materialization tests. Real GGUF metadata, full
model parity, TaskChat automatic training orchestration, low-memory trunk
training, rotating held-out evaluations, and in-process sparse overlay
support are next acceptance steps. Runtime table materialization avoids
changing existing raw, mapped, direct-I/O or GPU gather paths. Do not claim
a Qwen4 quality gain or hardware speed improvement before real tests.


## TaskChat job runner

The TaskChat continual-skill-learning branch now exports a local verified
dataset from the specialist lane, including job.json and manifest.json.
On a training host with sufficient memory, install compatible PyTorch,
Transformers, numpy and psutil and run:

    python terminal/tools/ple_delta_fit.py --job-dir /path/to/ple-training/job --trunk trunk.gguf --table ple.gguf --hf-model /path/to/local/hf-checkpoint --out round1.pledelta --confirm-matching-hf

The CLI checks the frozen dataset and project splits, validates the GGUF
base hash and tokenizer, masks prompt tokens, requires explicit confirmation
of the HF/GGUF pairing and records local checkpoint file hashes. That
confirmation is not independent proof of weight equivalence. It refuses
insufficient memory for its initial full-model load. It does not solve
the low-memory Qwen4 trunk training problem. The local dataset verification
and masking smoke checks passed; actual Transformers model loading and
training remain untested.
