# 11 — Parity Comparison Methodology (verdict superseded)

> **SUPERSEDED 2026-11-21:** the comparison has been executed. Final verdict:
> **strict FAIL**, `accepted = false`, exit 1, solely on top-5
> (4094/4096). See
> [13_p1_final_verdict_and_forensics.md](13_p1_final_verdict_and_forensics.md)
> for the authoritative result and forensics. This file retains the
> methodology record.

**Historical status: PENDING** (superseded). `FINAL_4K_PARITY = FAIL`
(per the executed comparison). No parity claim beyond the recorded gates.

## Comparison path chosen: LOCAL (not a Kaggle compare kernel)

The original plan (Phase 3–4) envisioned a CPU-only compare kernel mounting
both producers via `kernel_sources`. That is blocked because the TPU producer
kernel ended **ERROR** (libtpu teardown crash) and Kaggle rejects ERROR-state
kernels as `kernel_sources`. The reference v3 ended COMPLETE (mountable), but
the TPU side is not. With the user's delegated decision ("[No preference]" →
local comparison, **no new TPU dispatch**), the comparison runs locally:

- `CPU_COMPARE_KERNEL = NONE` (local comparison instead).
- Both output sets downloaded to `<WORKSPACE>/p1_outputs/` and verified.
- `TPU_NEW_DISPATCH_COUNT = 0` preserved.

## Command

```bash
cd "<WORKSPACE>/Qwen3.8-27b-TPU/kaggle/4k_harness"
python compare_4k.py \
  --tpu-run        "<WORKSPACE>/p1_outputs/tpu" \
  --reference-run  "<WORKSPACE>/p1_outputs/ref_v3" \
  --output         "<WORKSPACE>/p1_outputs/comparison_4k.json"
```

## What `compare_4k.py` does (fail-closed)

- Validates the reference report (model_id, revision, status
  `MEASUREMENTS_COMPLETE`, ids_sha256, reference mode, provenance
  `PARTIAL_MANIFEST_PINNED`).
- Validates the TPU report: exact 26 stage tags in order, exact 3 compile
  labels in order, 8-device telemetry per stage + final, `peak == max(device
  peaks)`, decode steps 8 / trace 1, boolean gates present.
- Verifies chunk coverage: exactly the 16 expected `(256,248320)` files in each
  of `tpu_logits/` and `reference_logits/`; no missing/duplicate/extra.
- Streams matching chunks in **float64** accumulators (64-row blocks):
  - `mrel = sum|tpu-ref| / sum|ref|`
  - `cosine = dot / (sqrt(tpu_sq_sum)·sqrt(ref_sq_sum))`
  - `max_abs_error`
  - top-1 match count over 4096 positions
  - top-5 5/5 overlap over 4096 positions
  - finiteness of every logit
- Re-derives mrel/cosine from the accumulated sums and rejects inconsistency
  (>1e-9). No `all([])` pass path; no default HBM value.
- Applies gates and writes `comparison_4k.json` with `PASS`/`FAIL` and the
  exact failing check. Exit 0 only if accepted.

## Acceptance gates

| Gate | Threshold |
|---|---|
| mrel | < 5e-3 |
| cosine | > 0.999 |
| top-1 | match at all 4096 positions |
| top-5 | 5/5 overlap at all 4096 positions |
| peak HBM | < 15,500,000,000 B every chip |
| decode traces | exactly 1 for 8 steps |
| compile | each ≤ 1200 s |
| inputs | revision + tokenizer hashes + 4096 ID hash match |

## Required final report fields (to be filled on verdict)

| Field | Current value |
|---|---|
| TPU_RUN | `gerahoun/qwen38-4k-p1` v2, MEASUREMENTS_COMPLETE (kernel ERROR at teardown) |
| REFERENCE_RUN | `gerahoun/qwen38-4k-ref` v3, COMPLETE / MEASUREMENTS_COMPLETE |
| TPU_OUTPUT_INVENTORY | 18 files: report + hidden + 16 chunks (verified) |
| REFERENCE_OUTPUT_INVENTORY | 18 files: report + hidden + 16 chunks (verified) |
| INPUT_ALIGNMENT | YES (ids_sha256 `f725f2eb…` identical) |
| MODEL_REVISION_MATCH | YES (`1d4bf0f2…` identical) |
| CPU_COMPARE_KERNEL | NONE (local comparison; TPU producer ERROR → unmountable) |
| POSITIONS_COMPARED | 4096 |
| MREL | 1.0081997018062082e-04 (PASS) |
| COSINE | 0.9999999006280907 (PASS) |
| TOP1_MATCH | 4096/4096 (PASS) |
| TOP5_MATCH | 4094/4096 (**FAIL**) |
| MAX_HBM_PER_CHIP | chip0 15,315,069,440 B; chips1–7 8,551,954,944 B (all < 15.5 GB) |
| COMPILE_BUDGET | 590.02 / 2.54 / 308.42 s, all ≤ 1200 s |
| FINAL_4K_PARITY | **FAIL** (strict; top-5 gate only) |
| TPU_NEW_DISPATCH_COUNT | 0 |
| TPU_RETRY_COUNT | 0 |
| PRODUCTION_NUMERICS_MODIFIED | NO |

## After the verdict

- If PASS: P1 4K FP32 parity validated; record exact metrics here and in a new
  status document. Stop (no BF16/8K without new authorization).
- If FAIL: report the exact failing gate and per-position divergence; begin
  numerical diagnosis (GDN recurrence, RoPE, dtype handling) — no threshold
  relaxation permitted.