# 13 — P1 Final Verdict and Forensic Analysis

**Status: FINAL (2026-11-21).** Strict, fail-closed record of the P1 4K FP32
parity evaluation. The verdict is **FAIL**. No threshold was relaxed, no
numerical code was modified, and no rerun was attempted. This file supersedes
the pending status in [11_parity_comparison_pending.md](11_parity_comparison_pending.md).

## 1. Strict verdict (`comparison_4k.json`)

| Field | Value |
|---|---|
| status | **FAIL** |
| accepted | **false** |
| exit code | **1** |
| generated_at_utc | 2026-11-21T02:39:23.775674+00:00 |
| tp5 gate | **top5_match = 4094 / 4096** (2 positions short) |

| Gate | Threshold | Measured | Result |
|---|---|---|---|
| mrel | < 5e-3 | **1.0081997018062082e-04** | PASS |
| cosine | > 0.999 | **0.9999999006280907** | PASS |
| top-1 | all 4096 positions | **4096 / 4096** | PASS |
| top-5 | 5/5 overlap all positions | **4094 / 4096** | **FAIL** |
| peak HBM | < 15,500,000,000 B per chip | **15,315,069,440 B (chip 0)**; 8,551,954,944 B (chips 1–7) | PASS |
| decode traces | exactly 1 for 8 steps | **1** | PASS |
| compiles | each ≤ 1200 s | **590.02 / 2.54 / 308.42 s** | PASS |
| inputs | revision + tokenizer + ID hash | revision `1d4bf0f2…`, ids `f725f2eb…` | PASS |

Additional metrics: `abs_error_sum = 290481.5654386798`,
`ref_abs_sum = 2881190749.394954`, `max_abs_error = 0.9571988582611084`,
`positions = 4096`. Decode steady state 29.4–30.4 ms/token (step 0 =
122.95 ms), warm prefill **1.200 s**, load 830.21 s, TPU elapsed 4226.88 s.
The result is deterministic: two independent `compare_4k.py` executions
produced byte-identical metric values.

**The strict FAIL stands. The 4K top-5 gate is not met and is not claimed.**

## 2. Forensic findings (local, read-only)

### 2.1 The two top-5 misses are rank-5/6 near-tie swaps

| Position | Input token | Swap | Ref margin (rank5−rank6) | TPU margin | top-1 | Per-pos mrel | Per-pos cosine | Per-pos max_abs |
|---|---|---|---|---|---|---|---|---|
| 3473 | 279 | 9057 ↔ 272 | **0.0083627701** | 0.0294399261 | match | 1.320713366712e-03 | 0.999998834245250 | 0.0490789413 |
| 3661 | 220 | 11316 ↔ 248059 | **0.0143966675** | 0.0032787323 | match | 5.701629547139e-03 | 0.999981478894255 | 0.3075821400 |

Both are boundary effects between adjacent near-tied logits, not wrong
argmax. At 3473 the reference margin is ~0.065 % of the top-1 logit.

### 2.2 The 0.9572 max error is a mid-rank offset, not a ranking flip

- Global `max_abs_error = 0.957198858261` at **position 2701, vocab_id 5758**
  (TPU 3.2347965240 vs reference 2.2775976658, signed diff +0.9571988583).
- At that position top-1 **and** top-5 still match; per-position
  `mrel = 1.563891786499e-02`, `cosine = 0.999854579918949`.
- The top-10 worst positions (2701, 3661, 2504, 2672, 2377, 2174, 2702, 2345,
  3032, 3631) all have matching top-1; only 3661 fails top-5.
- **Origin is the 64-layer backbone, not lm_head:** hidden-state
  `max_abs = 0.354` at the same `(pos = 2701, dim = 4479)`, hidden
  `mrel = 3.481384408e-02` at that position, and the per-chunk hidden error
  curve tracks the logit error curve.
- **No chunking or boundary bug:** position 0 max_abs = 7.87e-6; mean max_abs
  at 64-boundaries 0.00206 < interior 0.00284; Pearson(position, max_abs) =
  0.085. Error grows across chunks (mrel 8.32e-6 at 0–256 → 1.3–2.2e-4 by
  2048+; peak 2.227168593e-04 at 2560–2816), consistent with accumulated
  FP32-path drift concentrated at specific positions rather than a systematic
  projection defect.
- **No gross JAX 0.11.0 vs 0.10.2 regression at the P0 cross-check points:**
  position 511 max_abs = 2.026558e-4 (P0 512: 1.95e-4); position 1023
  max_abs = 3.757477e-4 (P0 1024: 3.15e-4). Same order, slightly higher at
  1023.

### 2.3 `_partial_rope` precision sanity check (local CPU)

Compared `kaggle/latest/qwen35_jax.py::_partial_rope` cos/sin against official
`transformers==5.16.1` `Qwen3_5TextRotaryEmbedding` for positions 0..4095,
geometry `HD=256, RD=64, theta=1e7`, float32:

| Quantity | max_abs | mrel |
|---|---|---|
| cos | **5.960464477539e-08** (1 ULP) | 4.026404954977e-09 |
| sin | **5.960464477539e-08** (1 ULP) | 3.963938423953e-09 |

Both implementations compute `inv_freq` and `freqs` in **float32** (JAX:
`jnp.arange(..., dtype=jnp.float32)`; official: `torch.arange(..., dtype=torch.float)`
with autocast disabled, `attention_scaling = 1.0`). There is no float32-vs-
float64 discrepancy. Values at pos 511/1023/2701/3473/3661/4095 differ by at
most 5.96e-8; sin is often bit-exact. Caveat: local torch was 2.12.1+cpu,
whereas the reference run used torch 2.10.0+cpu.

**Conclusion:** RoPE precision is ruled out as a source of the 0.9572 error or
the top-5 misses.

## 3. Recovered generation-parity verification (Nov 3/5 artifacts)

Source files recovered from `gerahoun/qwen38-generation-parity`:

| File | Path | SHA-256 |
|---|---|---|
| `tpu_report.json` | `<WORKSPACE>/p1_outputs/generation_parity_archive/tpu_report.json` | **039dff4e37dcd8bf6b7eee17af8464a440ecb2d29806bc27245aa7b4d8454f47** (matches expected) |
| `report.json` | `<WORKSPACE>/p1_outputs/generation_parity_archive/report.json` | 1deebd5d270b6dd0ca57fedfdabe2e27e50686742f76db5b6919b2b593fd6ea9 |

- TPU run source commit: **`f14abb224bd8aacafd4b2f211a17984434e49c0e`**
- Reference report source commit: **`711088d65d432f5a918b2741f83db8cacf52f86b`**
- `report.tpu_report_sha256` = `039dff4e…4f47` (cross-check matches).
- **13/13 shared core files byte-identical** to `kaggle/latest/SHA256SUMS`
  (`qwen35_jax.py`, `qwen38_model.py`, `qwen38_decode.py`,
  `qwen38_generation.py`, `m3_1_loader.py`, `m3_1_kaggle.py`, `m3_2_ref.py`,
  `logit_capture.py`, `run_reference_recovery.py`, `checkpoint.json`,
  `text_acceptance.json`, `generation_config.json`, `precision_oracle.npz`).
  Only `run_fp32_tpu.py` (the run driver) is outside the P0 payload.
- **6/6 prompts exact token-for-token match** (en_arithmetic, fa_arithmetic,
  en_sentence, fa_sentence, en_follow_instruction, code).
- **63/63 teacher-forced steps** (3+3+11+27+2+17) pass on **both backends**:
  CPU `all_match = True`, min margin 0.035907745361328125; Tesla T4 CUDA
  `all_match = True`, min margin 0.03591346740722656.

This confirms the historical Nov-3/Nov-5 generation-parity claim was executed
with byte-identical core modules to the P0 freeze.

## 4. What this forensic pass rules out

1. RoPE (`inv_freq`, `cos`, `sin`): ≤ 1 ULP, float32 in both stacks — **ruled out**.
2. lm_head 256-position chunking bug: hidden-state error at the worst position
   already equals the logit error scale — **ruled out as the origin** (the
   divergence is upstream).
3. Chunk-boundary / position-0 artifact: boundary rows are cleaner than
   interior rows — **ruled out**.
4. Gross JAX-version regression at 512/1024-equivalent positions — **no
   evidence**.
5. Ranking instability: both top-5 misses are near-tie swaps at reference
   margins of 0.0084 / 0.0144 — consistent with accumulated FP32 drift, not a
   structural ranking error.

Root cause not yet isolated to a specific layer/operation; that work is **not
started** and requires new authorization.

## 5. Non-softening statement

This archive records the strict FAIL on the 4K top-5 gate exactly as produced
by the unmodified `compare_4k.py`. No gate was reinterpreted, no threshold
changed, no outputs regenerated, no alternates substituted. `PRODUCTION_
NUMERICS_MODIFIED = NO`, `TPU_NEW_DISPATCH_COUNT = 0`, `TPU_RETRY_COUNT = 0`.