# 08 — Reference Attempt v3: Successful FP32 Reference

Kernel `gerahoun/qwen38-4k-ref`, version 3 (CPU, TPU VM host 396 GB RAM).
Pushed 2026-11-19 (user-approved); reached **COMPLETE /
`MEASUREMENTS_COMPLETE`** 2026-11-20. First clean reference run after two
environment failures. Authoritative source:
`<WORKSPACE>/p1_outputs/ref_v3/run_4k_reference_report.json`.

## The fix that worked (setup-cell-only vs v2)

```
pip(["--index-url", "https://download.pytorch.org/whl/cpu",
     "torch==2.10.0", "torchvision==0.25.0", "torchaudio==2.10.0"])
pip(["transformers==5.16.1", "safetensors"])
import torch, transformers, safetensors, torchvision, torchaudio
import torchvision.ops
from transformers.models.qwen3_5 import modeling_qwen3_5   # fail-fast check
```

The full torch ecosystem (torch 2.10.0 / torchvision 0.25.0 / torchaudio
2.10.0) is now ABI-aligned. The early qwen3_5 modeling import exercises the
exact chain that crashed twice, before the weight download. Bootstrap, run,
and report cells and metadata were byte-identical to v2 (diff-proven against
`kaggle kernels pull`). Numerical code, dataset, and thresholds untouched.

## Identity and provenance

| Field | Value |
|---|---|
| status | `MEASUREMENTS_COMPLETE` |
| started_at_utc | `2026-11-20T01:06:31.650300+00:00` |
| model_id | `Qwen/Qwen3.8-27B` |
| revision | `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` |
| reference_provenance | `PARTIAL_MANIFEST_PINNED` |
| input | length 4096, batch 1, ids_sha256 `f725f2ebd38af563156825beaa89d8f25f5610245b867949ee95d7d40c46ab52` |
| elapsed_s | 2163.196915601 |

Reference mode (matches pin exactly): official HF Qwen3_5 modules via
`StreamedQwen35Ref`, dtype float32, tf32 false, weights "BF16 checkpoint cast
to FP32".

Reference bundle hashes (match `REFERENCE_FILES` pins):

| File | SHA-256 |
|---|---|
| m32_streamed_ref.py | `d0108c41dfde5c77aeedf9296eaa6d929c2a4ca979b540f8657a088116dba3ca` |
| reference_sequence.py | `e5b5eacc53c6b2d8d5c9799f9f5d22629ce8502f345a693ab53c6fd4c35f27d2` |
| source_manifest.json | `b0743def8dd01e5673822898aa3e1421ff77da1f71cfcbe6409d260f857067f7` |

Tokenizer hashes: identical to the pinned set (chat_template.jinja,
config.json, merges.txt, tokenizer.json, tokenizer_config.json, vocab.json —
see [04](04_harness_contract_and_gates.md)).

## Environment

| Field | Value |
|---|---|
| torch | 2.10.0+cpu |
| python | 3.12.16 (main, Oct 28 2026) [GCC 14.2.0] |
| backend | cpu |
| tf32 | false |
| device | cpu |
| torch.set_num_threads | 2 |
| matmul precision | highest |

## Forward pass

| Field | Value |
|---|---|
| reference_forward.seconds | 1223.2785007880002 (~20.4 min) |
| hidden_shape | [1, 4096, 5120] |
| hidden_dtype | torch.float32 |
| host_rss_peak_gb | 22.013404 |

## Logits chunks (16, each (256, 248320) float32)

| Start–End | File | Seconds | host_rss_gb |
|---|---|---:|---:|
| 0–256 | logits_0000_0256.npy | 4.3036439349998545 | 15.585896 |
| 256–512 | logits_0256_0512.npy | 4.363521539999965 | 15.585896 |
| 512–768 | logits_0512_0768.npy | 4.33124686300016 | 15.585896 |
| 768–1024 | logits_0768_1024.npy | 4.3717713700002605 | 15.585896 |
| 1024–1280 | logits_1024_1280.npy | 4.311855224000283 | 15.585896 |
| 1280–1536 | logits_1280_1536.npy | 4.396857779000129 | 15.585896 |
| 1536–1792 | logits_1536_1792.npy | 4.31260664399997 | 15.5859 |
| 1792–2048 | logits_1792_2048.npy | 4.399694667999938 | 15.5859 |
| 2048–2304 | logits_2048_2304.npy | 4.307856535000155 | 15.585904 |
| 2304–2560 | logits_2304_2560.npy | 4.390516407999712 | 15.585904 |
| 2560–2816 | logits_2560_2816.npy | 4.319280974000321 | 15.585916 |
| 2816–3072 | logits_2816_3072.npy | 4.386934475000089 | 15.585916 |
| 3072–3328 | logits_3072_3328.npy | 4.312281238000196 | 15.58592 |
| 3328–3584 | logits_3328_3584.npy | 4.365782174000287 | 15.585928 |
| 3584–3840 | logits_3584_3840.npy | 4.332522696000069 | 15.58594 |
| 3840–4096 | logits_3840_4096.npy | 4.388347691000035 | 15.58594 |

`chunk_count = 16`. Each file 254,279,808 B (data + 128 npy header). Hidden
`reference_hidden_4096.npy` `(1,4096,5120)` float32 (83,886,208 B).

## Input alignment with the TPU run

Both reports agree on model_id, revision `1d4bf0f2…`, and ids_sha256
`f725f2eb…`, and both produce 16 chunks of `(256,248320)` covering positions
0–4096 plus a `(1,4096,5120)` hidden state. `MODEL_REVISION_MATCH = YES`,
`INPUT_ALIGNMENT = YES`.

## Output inventory (Kaggle side, 18 files)

```
4k_ref/run_4k_reference_report.json
4k_ref/reference_hidden_4096.npy
4k_ref/reference_logits/logits_0000_0256.npy … logits_3840_4096.npy  (16)
```

## Notes

- Host RSS peak 22.0 GB confirms the harness's ≥32 GB host-RAM requirement was
  the right call; a 30 GB pure-CPU Kaggle kernel would have been marginal.
- Because v3 ended COMPLETE, its outputs *are* mountable via `kernel_sources`
  (unlike the ERROR-state TPU kernel). The chosen comparison path remains
  local (no new TPU dispatch).