# 02 — P0 Source Freeze and Provenance

Source: [`docs/status_2026-11-07.md`](../status_2026-11-07.md). P0 closed
2026-11-07. It proves the state of the completed 2026-11-06 Kaggle run and the
exact recovered source snapshot. It explicitly does **not** claim production
readiness, BF16-activation readiness, or 4K parity.

## Status summary

| Item | Value |
|---|---|
| Model | `Qwen/Qwen3.8-27B`, revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` |
| Kaggle kernel | `gerahoun/qwen38-context-profile` |
| Kaggle version | **UNRESOLVED** (unversioned pull) |
| Proven run | 2026-11-06 21:22:43.493 UTC; report `MEASUREMENTS_COMPLETE` |
| Machine | Kaggle TPU v5e-8, 8 × TPU v5 lite, 16.909 GB HBM/chip |
| JAX | 0.10.2 |
| Validated context | 512 and 1024 tokens, FP32 activation diagnostic mode |
| Freeze commit | `a8768bf6e8b6edfa4b19e8634ec787f9884af186` (`main`) |
| Author source commit | `daef01e4bc4cc156a5ee5ffe872ffc0fad39d155`, clean tree |
| 4K parity (at P0) | **NOT TESTED** |
| BF16 production activations | **NOT VALIDATED** |

## Provenance evidence chain

| Field | Value |
|---|---|
| Kernel ID | `gerahoun/qwen38-context-profile` |
| Last-run timestamp | `2026-11-06T21:22:43.493000Z` |
| Report start | `2026-11-06T21:24:58.458086+00:00` |
| Report elapsed | 5312.879939 s |
| Report status | `MEASUREMENTS_COMPLETE` |
| Devices | 8 × `TPU v5 lite` |
| JAX | 0.10.2 |
| Pulled notebook SHA-256 | `8363d0415f22d513c758332b227e6ab287bac6670e6140baf98dcfc81100805b` |
| Context-profile report SHA-256 | `4664ed38d4b7c17fd398d1db0b3485f8d953ced33f0ebd622dee74b729f5f557` |
| Embedded source manifest SHA-256 | `da854b4de97b8e1a37318660a8d757b0eb6a0b227646c7393c518b4121c48492` |
| Author source commit | `daef01e4bc4cc156a5ee5ffe872ffc0fad39d155`, clean tree |

All **15** payload files in the embedded `source_manifest.json` were verified
byte-for-byte after base64 extraction from notebook cell index 1. Recorded in
`kaggle/latest/extraction_manifest.json` and `kaggle/latest/SHA256SUMS`
(24 entries covering every snapshot file except itself).

**Credential gate:** the previously exposed Kaggle token was treated as
compromised; no authenticated Kaggle call was made during P0 because rotation
could not be verified. The version ambiguity is reported, not guessed.

## Recovered source inventory (`kaggle/latest/`)

| File | Role |
|---|---|
| `qwen35_jax.py` | GDN kernels and layer ops; FP32-opmath SiLU/sigmoid helpers |
| `qwen38_model.py` | Layer dispatch, prefill hidden states, all-position logits |
| `qwen38_generation.py` | Cache-capturing prefill, decode input prep, greedy loop |
| `qwen38_decode.py` | One-token decode; fixed-capacity KV cache and FP32 mode |
| `m3_1_loader.py` | One-shard-at-a-time streaming safetensors loader |
| `m3_1_kaggle.py` | Real geometry, flat-to-nested parameter packing |
| `m3_2_ref.py` | `mrel` / cosine metrics in FP64 |
| `logit_capture.py` | Portable logit-vector capture |
| `run_reference_recovery.py` | Input verification and reference recovery |
| `run_context_profile.py` | 512/1024 HBM, timing, cache-consistency driver |

Plus 4 JSON fixtures, 1 NPZ precision oracle, 1 embedded source manifest, the
verbatim pulled notebook, `provenance/run_correlation.json`,
`extraction_manifest.json`, `diffs/SUMMARY.json`, raw/LF diffs, `SHA256SUMS`.

Diff vs local September copies: identical `m3_1_kaggle.py`, `m3_1_loader.py`,
`m3_2_ref.py`, `qwen38_model.py`; differ `qwen35_jax.py` (+15/−5) and
`qwen38_decode.py` (+31/−6) normalized (local stale CRLF, recovered LF).
Byte exactness restored via `.gitattributes` (`* -text`) + renormalization;
all 24 committed blobs re-verified against `SHA256SUMS`.

## P0 numerical verification (512/1024, FP32 diagnostic)

Precision microcheck:

| Probe | mrel | cosine |
|---|---:|---:|
| dot | 1.3144495e-07 | 0.999999999999989 |
| SiLU | 1.5526609e-07 | 0.999999999999992 |
| sigmoid | 3.0676921e-07 | 0.999999999999939 |

Last-position logits (248,320-vocab, FP64 metrics):

| Comparison | mrel | cosine | max abs | top-1 | top-5 |
|---|---:|---:|---:|---|---|
| TPU 512 vs CUDA FP32 ref | 4.8016e-06 | 0.9999999999875 | 2.151e-04 | match | 5/5 |
| TPU 512 vs CPU FP32 ref | 3.8195e-06 | 0.9999999999910 | 1.950e-04 | match | 5/5 |
| TPU 1024 vs CUDA FP32 ref | 2.5573e-05 | 0.9999999996826 | 3.475e-04 | match | 5/5 |
| TPU 1024 vs CPU FP32 ref | 2.5600e-05 | 0.9999999996829 | 3.153e-04 | match | 5/5 |
| CUDA vs CPU ref, 512 | 2.1550e-06 | 0.9999999999975 | 8.869e-05 | match | 5/5 |
| CUDA vs CPU ref, 1024 | 6.2703e-06 | 0.9999999999811 | 7.519e-05 | match | 5/5 |

Cache consistency (496 prefill + 16 decode vs 512 prefill): mrel 2.7405e-06,
cosine 0.9999999999952, max abs 1.082e-04, top-1 match; decode trace count 1.

Historical (NOT re-measured by P0, not part of the freeze): single-layer GDN
and full-attention parity mrel 2.4e-4 / 3.1e-4; four-layer greedy 64/64,
cosine 0.999901; 12-step decode 13/13 tokens; real-27B prompt0 (2026-09)
last-position cosine 0.999984493, greedy 271==271; generation-parity artifact
(2026-11-05, commit `711088d65d432f5a918b2741f83db8cacf52f86b`) references a
TPU report SHA-256 `039dff4e37dcd8bf6b7eee17af8464a440ecb2d29806bc27245aa7b4d8454f47`
that is **not** in the snapshot.

## P0 performance / HBM (November 6 run)

| Measurement | 512 | 1024 |
|---|---:|---:|
| Load time | 22.209 s | 22.209 s |
| Prefill cold (incl. compile) | 744.771 s | 448.823 s |
| Prefill warm | 0.153 s | 0.309 s |
| Decode first step (compile) | 220.482 s | 219.480 s |
| Decode steady state | 17.3–18.1 ms | 19.2–19.9 ms |
| Decode trace count | 1 | 1 |
| Peak HBM (any chip) | 12.932 GB | 12.932 GB |
| Live HBM after load/chip | 7.027 GB (dev 0) | 7.465 GB |
| Host RSS peak | 11.241 GB | 11.241 GB |
| Session elapsed | 5312.880 s | |

## Explicit non-claims (P0)

- No BF16 production-readiness claim.
- No 4K parity claim.
- No claim that the recovered notebook maps to a specific Kaggle version.
- No claim that historical generation-parity TPU results were re-run on the
  frozen source.