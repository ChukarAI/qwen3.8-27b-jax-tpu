# 04 — 4K Harness Contract, Pins, and Gates

Sources: `kaggle/4k_harness/harness_contract.py`, `pinned_4k_inputs.json`,
`PLAN.md`, `compare_4k.py`, `reference_bundle/source_manifest.json`.

## Contract constants (`harness_contract.py`)

| Constant | Value |
|---|---|
| `LENGTH` | 4096 |
| `CHUNK` | 256 |
| `VOCAB` | 248320 |
| `DECODE_STEPS` | 8 |
| `EXPECTED_DECODE_TRACES` | 1 |
| `EXPECTED_DEVICES` | 8 |
| `COMPILE_BUDGET_S` | 1200.0 |
| `HBM_GATE_BYTES` | 15,500,000,000 (15.5 decimal GB, not GiB) |

HBM gate is **strict**: `max_peak_bytes < 15_500_000_000`; exactly-at fails.

### Expected 26 stages (exact order)

```
after_load
after_prefill
after_lm_head_chunk_0      after_lm_head_chunk_256
after_lm_head_chunk_512    after_lm_head_chunk_768
after_lm_head_chunk_1024   after_lm_head_chunk_1280
after_lm_head_chunk_1536   after_lm_head_chunk_1792
after_lm_head_chunk_2048   after_lm_head_chunk_2304
after_lm_head_chunk_2560   after_lm_head_chunk_2816
after_lm_head_chunk_3072   after_lm_head_chunk_3328
after_lm_head_chunk_3584   after_lm_head_chunk_3840
after_decode_step_0 … after_decode_step_7   (8 records)
```

### Expected 3 compiles (exact order)

```
prefill_4096_hidden_cache
lm_head_chunk_256
decode_step_capacity_4128
```

Missing, duplicate, unexpected, or reordered records fail. Each stage and the
final snapshot must report independent `peak_bytes_in_use` for all 8 devices;
missing/non-integer/negative values abort. No default value substituted; no
`all([])` empty-collection pass path.

## Pinned inputs (`pinned_4k_inputs.json`)

| Field | Value |
|---|---|
| status | `PREPARED_NOT_EXECUTED` (at P0) |
| model_id | `Qwen/Qwen3.8-27B` |
| revision | `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` |
| tokenizer_class | `Qwen2Tokenizer` |
| length / batch | 4096 / 1 |
| cache_capacity | 4128 |
| ids_dtype | int32 |
| ids_sha256 | `f725f2ebd38af563156825beaa89d8f25f5610245b867949ee95d7d40c46ab52` |
| compile_budget_seconds | 1200 |
| decode_steps | 8 |
| expected_decode_traces | 1 |

Prompt construction: pinned `text_acceptance.json` cases concatenated with
separator token **198**; base_tokens **166**;
base_sha256 `fdf80344135085eab68a07ece6da4e901219360f135510d145da031b38384fef`;
deterministic tiling to 4096. Both TPU and reference rebuild IDs from the same
fixture and abort on any per-case/base/4096/revision/tokenizer hash mismatch.
No runtime tokenizer encoding.

### Tokenizer hashes

| File | SHA-256 |
|---|---|
| chat_template.jinja | `c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041` |
| config.json | `191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab` |
| merges.txt | `a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d` |
| tokenizer.json | `0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3` |
| tokenizer_config.json | `b11349aafa7cdc6a320767cf7ceb29ed82f7eda5d65e8e0819e76f0ce947bf27` |
| vocab.json | `ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003` |

### Gates

| Gate | Threshold |
|---|---|
| mrel | `< 0.005` |
| cosine | `> 0.999` |
| top-1 | match at all 4096 positions |
| top-5 | 5/5 overlap at all 4096 positions |
| peak HBM | `< 15.5 GB` every chip |
| decode traces | exactly 1 for 8 steps |
| compile | each fresh compile `<= 1200 s` |
| inputs | revision + tokenizer hashes + 4096 ID hash match |

Reference mode pin: official HF `Qwen3_5` modules via `StreamedQwen35Ref`,
dtype float32, tf32 false, weights "BF16 checkpoint cast to FP32".

## Reference bundle provenance (`reference_bundle/`)

Vendored byte-for-byte; `REFERENCE_PROVENANCE = PARTIAL_MANIFEST_PINNED`.

| File | SHA-256 |
|---|---|
| m32_streamed_ref.py | `d0108c41dfde5c77aeedf9296eaa6d929c2a4ca979b540f8657a088116dba3ca` |
| reference_sequence.py | `e5b5eacc53c6b2d8d5c9799f9f5d22629ce8502f345a693ab53c6fd4c35f27d2` |
| source_manifest.json | `b0743def8dd01e5673822898aa3e1421ff77da1f71cfcbe6409d260f857067f7` |

`source_manifest.json` names Git commit
`34867333a6cc77f9fd7eb13fd0897bc17ac56a52` (clean tree), which is **not** in
local Git object storage → `REFERENCE_ORIGIN_COMMIT = UNAVAILABLE`.
Authenticity rests on the complete SHA-256 values, not a verifiable commit.

Full payload hashes in that manifest:

| File | SHA-256 |
|---|---|
| m32_streamed_ref.py | `d0108c41dfde5c77aeedf9296eaa6d929c2a4ca979b540f8657a088116dba3ca` |
| reference_sequence.py | `e5b5eacc53c6b2d8d5c9799f9f5d22629ce8502f345a693ab53c6fd4c35f27d2` |
| logit_capture.py | `8a2394c5cfc2324c75ed7699af8b591c03b8bded301098b1d1254d9635877974` |
| run_context_reference.py | `d03a940731921496bdcc6ded0ef1e5a0aff0f9527d74b12a2366f9192e1fbab6` |
| test_m32_streamed_local.py | `9c273933ddd246ba119234d3fe56e31efcad0149a6845515f28440cf9bdf5932` |
| checkpoint.json | `734086f15323fcf744cd3b844a1980e0230a467a9cd7f55eeafe814d82a5eac2` |
| generation_config.json | `e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e` |
| text_acceptance.json | `369aa1f957dae240aeb52f93497eb3d106844fde22f176ec99574f5e2474885c` |
| context_reference.json | `ea48467ab5b8b3e55b3df900b263a163c2aa78e8c5c63237fb402cf07693e626` |

`run_4k_reference.py` verifies all three bundle hashes and scans the two
modules' imports (allowlist: contextlib, gc, json, os, time, types, torch,
transformers, safetensors) before adding to `sys.path`. Required deps:
torch 2.10.0, transformers 5.16.1, safetensors (unpinned). Any mismatch aborts.

## Memory budget rationale (PLAN.md)

Expected TPU pressure: ~6.7 GB weights + ~2.16 GB KV + ~0.08 GB hidden +
per-layer 4K attention transient (up to ~4.8 GB if XLA does not fuse
scores/softmax) + 0.25 GB lm_head chunk. Hence the mandatory 15.5 GB gate and
per-chip monitoring; OOM/gate breach is a valid harness outcome, not something
to work around. The 4.07 GB device-resident `(1,4096,248320)` logits tensor is
avoided by 256-position lm_head chunking on both TPU and reference paths.

## Abort conditions

Revision/tokenizer/per-case/base/4K-ID hash mismatch; any fresh compile
> 1200 s; any chip peak HBM ≥ 15,500,000,000 B; missing/duplicate/malformed
per-device telemetry; non-finite logits or incomplete chunk coverage; decode
retrace or > 1 trace; OOM at any stage. **No numerical changes permitted to
make a gate pass.**