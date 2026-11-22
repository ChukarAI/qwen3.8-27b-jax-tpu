# 03 — Verified Model Architecture and Checkpoint

Verified against checkpoint metadata and official source during P0 (see
[`docs/status_2026-11-07.md`](../status_2026-11-07.md) §2). Text-only scope for
the first milestone; vision/multimodal excluded.

## Top-level

| Property | Value |
|---|---|
| Model | `Qwen/Qwen3.8-27B` |
| Revision | `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` |
| Architecture family | `qwen3_5` (hybrid GDN + full attention) |
| Type | Text-only decoder |
| Layers | 64 total: 48 Gated DeltaNet + 16 full attention |
| Full-attention indices | 3, 7, …, 63 — rule `(i+1) % 4 == 0` |
| Hidden size | 5120 |
| FFN intermediate | 17,408 (dense SwiGLU) |
| Norm | RMSNorm with `(1+w)` |
| Vocabulary | 248,320 (padded) |
| `tie_word_embeddings` | false (separate embed and `lm_head`) |
| Max positions | 262,144 (config limit, not measured) |
| Tokenizer class | `Qwen2Tokenizer` |

## Gated DeltaNet (GDN) layers

- 16 key heads × 128; 48 value heads × 128.
- Depthwise causal Conv1d, kernel 4.
- `beta = sigmoid(b)`.
- `g = -exp(A_log) · softplus(a + dt_bias)`.
- In-kernel L2 normalization of q/k.
- Per-value-head RMSNorm gated by SiLU(z).
- FP32 recurrent state `(B, 48, 128, 128)`; raw conv state `(B, 10240, 4)`.

## Full-attention layers

- 24 query heads × 256; 4 KV heads × 256 (GQA 6:1).
- QK RMSNorm.
- Partial RoPE on 64 of 256 dimensions, theta `1e7`.
- Sigmoid output gate.
- `k_proj`/`v_proj` re-replicated after loading (4 KV heads cannot split over
  8 devices).

## Checkpoint

| Property | Value |
|---|---|
| Shards | 18 safetensors |
| Total tensors | 1,199 |
| Total bytes (BF16) | 55,562,855,904 |
| Text-path tensors | 851 |
| Text-path parameters | 26.896 B |
| Text-path bytes (BF16) | 53.792 GB |
| Excluded | Visual (333 tensors) and MTP (15 tensors) |

## Sharding / runtime (TPU v5e-8)

- Mesh `(data=1, tp=8)`.
- 2D weights split on the HF output axis; embeddings and `lm_head` split on
  the vocabulary axis; rank-1/rank-3 tensors replicated.
- Diagnostic mode: BF16 stored weights, FP32 activations and caches,
  `jax.default_matmul_precision('highest')`, FP32 GDN core math. This is the
  mode that produced all accepted numbers.
- Streaming loader peak host RSS 11.241 GB; model never materialized as a full
  host state dict.
- Fixed-capacity KV cache via `jax.lax.dynamic_update_slice` + scalar valid
  length → one decode executable reused across steps (trace count 1).

## Precision strategy note

Correctness over speed (AGENTS.md). BF16-activation production mode is **not
validated**; every accepted parity number uses FP32 activations/caches with
BF16 stored weights. The 4K campaign is an FP32 diagnostic gate, not a BF16
production experiment.