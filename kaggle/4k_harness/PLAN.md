# 4K FP32 diagnostic parity harness — prepared, not executed

Status: **PREPARED_NOT_EXECUTED**. P0 prepared these files only. No Kaggle
kernel was created, no notebook was uploaded, no TPU was allocated, and no
model was run.

## Purpose

Establish, on the frozen November 6 source, whether the FP32 diagnostic path
holds at a 4096-token context against the official Hugging Face FP32 reference:

1. Complete logits parity at every position (not just the last position).
2. `mrel < 5e-3`, `cosine > 0.999`, top-1 and top-5 match at every position.
3. Peak HBM below 15.5 GB on every TPU chip.
4. One decode trace/compile for the fixed-capacity cache, then no retrace.
5. Fresh compilation stays within a 20-minute budget.

This is a diagnostic gate, not a BF16 production experiment.

## Pinned inputs

`pinned_4k_inputs.json` pins:

- Model `Qwen/Qwen3.8-27B`, revision
  `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`.
- Tokenizer class and SHA-256 for `tokenizer.json`, `tokenizer_config.json`,
  `vocab.json`, `merges.txt`, `chat_template.jinja`, and `config.json`.
- The 166-token base built from the pinned `text_acceptance.json` cases with
  separator token 198, and the deterministic tiling rule.
- The resulting 4096-token `int32` array SHA-256
  `f725f2ebd38af563156825beaa89d8f25f5610245b867949ee95d7d40c46ab52`.
- KV capacity 4128, decode steps 8, compile budget 1200 s, and all gates.

Both the TPU and reference scripts rebuild the IDs from the same fixture and
abort if any per-case hash, the base hash, the 4096 hash, the revision, or a
tokenizer hash differs. No tokenizer encoding is performed at runtime.

## TPU path (`run_4k_tpu.py`)

- Streams the same 851 text tensors with `m3_1_loader.py`; re-replicates
  full-attention K/V projections; mesh `(data=1, tp=8)`.
- Runs the accepted diagnostic mode: BF16 stored weights, FP32 activations and
  caches, `jax.default_matmul_precision('highest')`.
- Prefill reuses `qwen38_generation.prefill_layer_with_cache` through a thin
  wrapper that returns the final normalized hidden state and the cache. Layer
  arithmetic is unchanged; no frozen module is edited.
- Avoids a 4.07 GB device-resident `(1, 4096, 248320)` logits tensor: the
  final norm output is projected through `lm_head` in 256-position chunks and
  written to host as `(256, 248320)` float32 `.npy` files.
- Then decodes 8 steps with `qwen38_decode.decode_step(..., compute_dtype=
  jnp.float32)` on the same fixed-capacity cache, recording trace count and
  per-step latency.
- Records `device.memory_stats()` for all 8 chips after load, prefill, every
  logits chunk, decode compile, and every decode step.
- Compiles with `lower().compile()` under a wall-clock budget; aborts the stage
  if compilation exceeds 1200 s.
- Writes `run_4k_tpu_report.json` and the logits chunks. It does not compare
  against the reference.

Expected memory pressure: ~6.7 GB weights + ~2.16 GB KV + ~0.08 GB hidden +
the per-layer 4K attention transient (up to ~4.8 GB if XLA does not fuse the
scores/softmax) + 0.25 GB lm_head chunk. This is why the 15.5 GB gate and
per-chip monitoring are mandatory; an OOM or gate breach is a valid harness
outcome, not a result to work around.

### Expected records and fail-closed telemetry

`harness_contract.py` is the single source of truth. The TPU report must
contain exactly these 26 stage records, in this order:

```
after_load
after_prefill
after_lm_head_chunk_0
after_lm_head_chunk_256
after_lm_head_chunk_512
after_lm_head_chunk_768
after_lm_head_chunk_1024
after_lm_head_chunk_1280
after_lm_head_chunk_1536
after_lm_head_chunk_1792
after_lm_head_chunk_2048
after_lm_head_chunk_2304
after_lm_head_chunk_2560
after_lm_head_chunk_2816
after_lm_head_chunk_3072
after_lm_head_chunk_3328
after_lm_head_chunk_3584
after_lm_head_chunk_3840
after_decode_step_0
after_decode_step_1
after_decode_step_2
after_decode_step_3
after_decode_step_4
after_decode_step_5
after_decode_step_6
after_decode_step_7
```

and exactly these 3 compile records, in this order:

```
prefill_4096_hidden_cache
lm_head_chunk_256
decode_step_capacity_4128
```

Missing, duplicate, unexpected, or reordered records fail the comparison. Each
stage and the final snapshot must report independent `peak_bytes_in_use` for all
8 devices; a missing device, missing value, non-integer value, or negative value
aborts the run. No default value is substituted.

HBM ceiling: `15.5 GB = 15_500_000_000 bytes` (decimal GB, not GiB). The gate is
strict: `max_peak_bytes < 15_500_000_000`. Exactly at the threshold fails.

## Reference path (`run_4k_reference.py`)

- Uses the official HF `Qwen3_5` modules via `StreamedQwen35Ref` and
  `device_reference(..., torch.float32)`, TF32 disabled, highest matmul
  precision.
- Mirrors `m32_streamed_ref.StreamedQwen35Ref.forward` for embedding, masks,
  rotary, the 64-layer loop, and final norm, but stops before `lm_head` and
  projects the normalized hidden state in the same 256-position chunks. This
  keeps the reference within host/device memory at 4K.
- Requires CPU with at least 32 GB host RAM or a GPU with at least 24 GB.
  A 16 GB T4 is not sufficient for 4K FP32 eager attention plus resident
  embed/lm_head.
- Writes the same chunk layout as the TPU path and a reference report with
  device, dtype, TF32 state, timing, host RSS, and CUDA peak memory.

### Reference bundle provenance

The reference modules are vendored byte-for-byte in `reference_bundle/`:

- `m32_streamed_ref.py` —
  `d0108c41dfde5c77aeedf9296eaa6d929c2a4ca979b540f8657a088116dba3ca`
- `reference_sequence.py` —
  `e5b5eacc53c6b2d8d5c9799f9f5d22629ce8502f345a693ab53c6fd4c35f27d2`
- `source_manifest.json` —
  `b0743def8dd01e5673822898aa3e1421ff77da1f71cfcbe6409d260f857067f7`

`REFERENCE_PROVENANCE = PARTIAL_MANIFEST_PINNED`. The source manifest names Git
commit `34867333a6cc77f9fd7eb13fd0897bc17ac56a52`, which is not available in
local Git object storage, so `REFERENCE_ORIGIN_COMMIT = UNAVAILABLE`.
Authenticity rests on the complete SHA-256 values above, not on a verifiable Git
commit.

`run_4k_reference.py` verifies all three hashes and scans the two modules'
imports before adding the bundle to `sys.path` or importing either module; any
mismatch aborts. Required dependencies: torch 2.10.0, transformers 5.16.1, and
safetensors (version not pinned by the origin manifest). The reference runner
enforces the torch and transformers versions.

## Comparison (`compare_4k.py`)

Streams matching chunks in float64 accumulators and computes:

- `mrel = sum |tpu - ref| / sum |ref|`
- cosine similarity
- maximum absolute error
- top-1 match count over 4096 positions
- top-5 overlap over 4096 positions
- finiteness and chunk coverage

It then validates the TPU and reference reports against the exact expected stage
and compile record sets, checks per-device HBM telemetry completeness, and
applies the parity, HBM, compile, and decode-trace gates. Missing, duplicate,
unexpected, empty, or malformed evidence fails; there is no `all([])` or default
negative-value pass path. Output: `comparison_4k.json` with `PASS`/`FAIL` and
the exact failing check.

## Acceptance

All of the following must hold:

| Gate | Threshold |
|---|---|
| mrel | `< 5e-3` |
| cosine | `> 0.999` |
| top-1 | match at all 4096 positions |
| top-5 | 5/5 overlap at all 4096 positions |
| peak HBM | `< 15_500_000_000 bytes` on every chip |
| decode traces | exactly 1 for 8 steps, no retrace |
| compile | each fresh compile `<= 1200 s` |
| inputs | revision, tokenizer hashes, and 4096 ID hash all match |

Any failure is reported as-is. No numerical changes are permitted to make a
gate pass.

## Abort conditions

- Model revision, tokenizer hash, per-case hash, base hash, or 4K ID hash
  mismatch.
- Any fresh compile exceeds 1200 s.
- Peak HBM on any chip reaches or exceeds 15,500,000,000 bytes (15.5 decimal GB).
- Missing, duplicate, or malformed per-device HBM telemetry.
- Non-finite logits or incomplete chunk coverage.
- Decode retrace or more than one decode trace.
- OOM at any stage.

## P1 execution sequence (only after explicit authorization)

1. Configure a rotated Kaggle credential outside this repository.
2. Upload the frozen `kaggle/latest` payload and the complete
   `kaggle/4k_harness` directory (including `harness_contract.py` and
   `reference_bundle/`) as a private Kaggle dataset; do not create a kernel
   version yet.
3. Run `run_4k_tpu.py` on TPU v5e-8; download the report and logits chunks.
4. Run `run_4k_reference.py` on CPU or a >=24 GB GPU; download chunks.
5. Run `compare_4k.py` locally or on a CPU host; archive the JSON report.
6. Record the exact Kaggle version, timings, HBM, and gate results in a new
   status document.

P0 stops before step 1.
