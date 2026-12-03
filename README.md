# Qwen3.5 / Qwen3.8 Dense Family — Pure JAX/XLA TPU Engine

[![Release](https://img.shields.io/github/v/release/ChukarAI/qwen3.8-27b-jax-tpu)](https://github.com/ChukarAI/qwen3.8-27b-jax-tpu/releases/tag/v1.1.0)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)
[![Hardware](https://img.shields.io/badge/Hardware-TPU_v5e--8-4285F4)](#)
[![HF Dataset](https://img.shields.io/badge/HF_Benchmarks-qwen--hybrid--jax--tpu--benchmarks-FFD21E)](https://huggingface.co/datasets/ChukarAI/qwen-hybrid-jax-tpu-benchmarks)

A minimal, inspectable **JAX/XLA** reference inference engine for the **Qwen3.5 / Qwen3.8** dense hybrid family (`0.8B`–`27B`), hardware-validated end-to-end on **Google Cloud TPU v5e-8** (`TP=8` and `TP=1`). Built for strict **FP32 numerical parity** against PyTorch, streaming weight loading without full host materialization, and layer-by-layer auditing of the hybrid Gated DeltaNet + Full-Attention architecture.

> **Scope:** This is a verifiable reference engine (`BS=1`, greedy decoding), not a high-throughput serving stack. For production serving, continuous batching, or OpenAI-compatible endpoints on TPU, use **vLLM-TPU**, **JetStream**, or **MaxText**.

### Quick Links

- **Latest Release:** [GitHub Release `v1.1.0`](https://github.com/ChukarAI/qwen3.8-27b-jax-tpu/releases/tag/v1.1.0)
- **Verified Benchmarks & Parity Artifacts (HF Dataset):** [`ChukarAI/qwen-hybrid-jax-tpu-benchmarks`](https://huggingface.co/datasets/ChukarAI/qwen-hybrid-jax-tpu-benchmarks)
- **Legacy `27B` Reference Card (HF):** [`ChukarAI/Qwen3.8-27B-JAX-TPU`](https://huggingface.co/ChukarAI/Qwen3.8-27B-JAX-TPU) *(upstream weights are streamed directly from official Qwen repos)*

### Current Status (`v1.1.0`)

| Area | Status | Verified Details |
|---|---|---|
| **Dense Text Models** | ✅ Verified | Single config-driven engine across `27B`, `9B`, `4B`, `2B`, `0.8B` (`Qwen3.6-27B` / `Qwen3.5-27B` layout verified) |
| **Tensor Parallelism** | ✅ Verified | `TP=8` across all 5 sizes; `TP=1` on `0.8B` (`3.96 ms/tok` BF16, `1.46×` vs `TP=8`) |
| **FP32 Parity & Generation** | ✅ Passed | Strict FP32 parity (`decode_trace_count = 1`) and `6/6` exact greedy generation across all 5 sizes |
| **BF16 Diagnostic Path** | ⚠️ Partial | `6/6` on `9B`/`4B`; `5/6` on `2B`/`0.8B` (documented single-token near-ties); `27B` BF16 not yet validated |
| **4096-Token Gate (`27B`)** | ⚠️ Known Limit | `4094/4096` top-5 match on `27B` (fully documented in parity reports) |
| **Serving / Batching** | — Out of Scope | `BS=1`, greedy decoding only; no sampling or continuous batching |
| **Vision / MTP / MoE** | — Planned | Text-only weights loaded; multimodal (`visual.*`), MTP, and MoE reserved for future releases |

## Architecture

v1.1 replaces the original 27B-only constants with a single
`QwenTextConfig` descriptor. One engine now covers **0.8B through 27B**:
the same streaming loader, TP-aware sharding, fixed-capacity KV cache,
layer-streamed FP32 reference, and fail-closed comparator run across the
family. The checkpoint format is unchanged: text tensors are loaded directly
from the official Hugging Face safetensors files, with vision and MTP tensors
excluded.

The models are hybrid decoders: **Gated DeltaNet (linear attention)** layers
plus **full-attention** layers every fourth layer, dense FFN, RMSNorm, and
partial RoPE. The 27B variants use 64 layers (48 GDN + 16 full attention),
hidden size 5120, FFN 17,408, vocabulary 248,320, and 64 rotary dimensions out
of 256 head dimensions. Smaller variants use the same pattern with smaller
widths and layer counts (see the compatibility matrix).

## Why Pure JAX/XLA?

- keep the complete text architecture readable and auditable;
- measure **strict FP32 parity** against the official PyTorch reference;
- make sharding **XLA-safe when KV heads do not divide the mesh** (the loader
  replicates rather than silently padding or dropping heads);
- keep the whole result **publicly reproducible on TPU v5e-8** from pinned
  checkpoints and pinned engine code.

## Dense family compatibility matrix (`v1.1.0`)

**Status legend**

- **TPU v5e-8 Parity Verified** - FP32 logits, cache consistency, one decode
  trace, and exact greedy generation all passed on 8 TPU v5e chips.
- **Drop-in Config & Tensor-Layout Verified** - config, layer split,
  tied/untied head, and the 851-tensor text inventory match the engine; no
  hardware run is claimed for that checkpoint.

| Model | Status | Pinned revision | Layers (GDN + full) | `lm_head` | Text tensors | Stored text payload (BF16) | Supported TP |
|---|---|---|---:|---|---:|---:|---|
| `Qwen/Qwen3.8-27B` | TPU v5e-8 Parity Verified | `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` | 64 (48 + 16) | untied | 851 | 53.79 GB | TP=8 |
| `Qwen/Qwen3.5-9B` | TPU v5e-8 Parity Verified | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` | 32 (24 + 8) | untied | 427 | not separately recorded | TP=8 |
| `Qwen/Qwen3.5-4B` | TPU v5e-8 Parity Verified | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` | 32 (24 + 8) | tied | 426 | 8.41 GB | TP=8 |
| `Qwen/Qwen3.5-2B` | TPU v5e-8 Parity Verified | `15852e8c16360a2fea060d615a32b45270f8a8fc` | 24 (18 + 6) | tied | 320 | 3.76 GB | TP=8 |
| `Qwen/Qwen3.5-0.8B` | TPU v5e-8 Parity Verified | `2fc06364715b967f1860aea9cf38778875588b17` | 24 (18 + 6) | tied | 320 | 1.50 GB | TP=8, TP=1 |
| `Qwen/Qwen3.6-27B` | Drop-in Config & Tensor-Layout Verified | `1cda14dd71a3f47115850eb790f416f165da1cb5` | 64 (48 + 16) | untied | 851 | 53.79 GB | TP=8 |
| `Qwen/Qwen3.5-27B` | Drop-in Config & Tensor-Layout Verified | `81a287ca484a5e71148f5beb7f367bb5286d70f9` | 64 (48 + 16) | untied | 851 | 53.79 GB | TP=8 |

The **stored text payload** is the unique BF16 text-path tensor bytes, excluding
vision and MTP tensors. It is not the same as **mesh HBM after load**, which
sums `bytes_in_use` across the TP=8 chips and includes replicated tensors and
runtime buffers; Table 2 reports both. The 9B stored payload was not recorded
separately, so its 18.86 GB figure is mesh HBM after load. The three 27B configs
share the same 851-tensor text inventory and 53.79 GB stored payload; their full
checkpoints are larger because they also contain vision and MTP tensors. The
3.6-27B and 3.5-27B rows are config and tensor-layout verified, not independently
hardware-measured.

## Hardware validation and benchmarks

All measurements use **batch size 1**, **greedy decoding**, **496 -> 512**
(16-step warm decode), and **disk-to-HBM load excluding the Hugging Face
download**. "Warm decode" excludes the first compiled decode step and reports
steady-state per-token latency.

### Table 1 - Strict FP32 parity vs. PyTorch reference

The reference is the official Hugging Face `Qwen3_5` text implementation in
FP32, with TF32 disabled and `highest` matmul precision. Metrics are computed
in FP64 from last-position logits (vocabulary 248,320).

| Model | 512 MRel | 512 cosine | 1024 MRel | 1024 cosine | Cache MRel | Cache cosine | Decode traces | FP32 generation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3.8-27B` | 4.8016e-06 | 0.9999999999875 | 2.5573e-05 | 0.9999999996826 | 2.7405e-06 | 0.9999999999952 | 1 | 6/6 |
| `Qwen3.5-9B` | 7.2528e-06 | 0.999999999978129 | 3.2218e-05 | 0.9999999994921058 | 1.0167e-06 | 0.9999999999993793 | 1 | 6/6 |
| `Qwen3.5-4B` | 2.4520e-05 | 0.9999999998126141 | 1.4093e-04 | 0.9999999907016197 | 3.9188e-06 | 0.9999999999960462 | 1 | 6/6 |
| `Qwen3.5-2B` | 3.7784e-06 | 0.9999999999951548 | 8.4107e-06 | 0.9999999999677662 | 2.2240e-06 | 0.9999999999975562 | 1 | 6/6 |
| `Qwen3.5-0.8B` | 2.4915e-06 | 0.9999999999967074 | 1.4327e-05 | 0.999999999901116 | 1.1142e-06 | 0.9999999999992558 | 1 | 6/6 |

All five rows pass the gates `MRel < 5e-3`, `cosine > 0.999`, top-1 and top-5
match, and `decode_trace_count = 1`. All five report **6/6 exact FP32 greedy
generations**.

The 27B row is the v1.0 FP32-only baseline. Its 512/1024/cache metrics are from
the frozen P0 run, and its 6/6 generation is the frozen v1.0 acceptance. The
v1.1 reruns cover the 9B, 4B, 2B, and 0.8B checkpoints; the 0.8B was run on
both TP=8 and TP=1.

**27B v1.0 FP32 baseline (512 / 1024):** load 22.209 s; host RSS peak 11.241 GB;
peak HBM 12.932 GB; warm prefill 153 / 309 ms; steady decode 17.3-18.1 /
19.2-19.9 ms/token.

### Table 2 - Production BF16 performance and memory footprint (TP=8)

| Model | Stored text payload (BF16) | Mesh HBM after load (TP=8) | Load | Host RSS peak | BF16 prefill 512 / 1024 | BF16 warm decode | Peak HBM | BF16 generation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3.5-9B` | not separately recorded | 18.86 GB (2.36 GB/chip) | 26.75 s | 12.45 GB | 73.90 / 143.17 ms | 8.72 ms/token | 8.593 GB | 6/6 |
| `Qwen3.5-4B` | 8.41 GB | 10.29 GB (1.29 GB/chip) | 3.91 s | 12.07 GB | 64.81 / 125.45 ms | 8.85 ms/token | 5.086 GB | 6/6 |
| `Qwen3.5-2B` | 3.76 GB | 4.97 GB (0.62 GB/chip) | 2.92 s | 10.67 GB | 16.07 / 29.92 ms | 5.70 ms/token | 3.052 GB | 5/6 |
| `Qwen3.5-0.8B` | 1.50 GB | 2.11 GB (0.27 / 0.26 GB/chip) | 3.14 s | 8.57 GB | 13.13 / 23.42 ms | 5.76 ms/token | 1.526 GB | 5/6 |

Mesh HBM after load is the sum of `load.hbm_after_load[*].bytes_in_use` across
the eight TP=8 chips. It includes replicated tensors and runtime buffers and is
not the unique stored text payload.

**27B is intentionally absent from Table 2.** v1.0 shipped FP32-only for 27B;
there is no production BF16 27B measurement to compare. The 27B FP32 baseline
is reported above and must not be mixed into the BF16 memory table.

BF16 greedy generation matches FP32 on 9B and 4B (6/6). The 2B and 0.8B TP=8
diagnostic paths each shift one prompt (`fa_sentence`) at a near-tie:

- **2B TP=8:** diverges at zero-indexed generated position 7 (the 8th decoded
  position) with an FP32 top-1/top-2 margin of **0.0558**.
- **0.8B TP=8:** diverges at zero-indexed generated position 8 (the 9th decoded
  position) with an FP32 top-1/top-2 margin of **0.0369**.

These are diagnostic near-tie shifts under BF16, not FP32 parity failures. All
FP32 rows remain 6/6.

At **1.29 GB/chip**, 4B decode is ICI/cast-bound rather than
HBM-bandwidth-bound. The BF16 path pays cast and collective (ICI) overhead, so
FP32 steady decode is slightly faster (**7.96 vs 8.85 ms/token**); BF16 prefill
remains faster (64.81 / 125.45 ms vs 94.44 / 184.36 ms). This is a small-model,
small-footprint effect, not a general BF16 regression.

### 0.8B single-chip (TP=1) validation

Verified on the single-chip `--tp 1` path with the same 512 / 1024 sequences and
496 -> 512 warm decode. FP32 parity passes all gates; BF16 remains diagnostic.

| Case | MRel | Cosine | Max abs | Top-1 | Top-5 |
|---|---:|---:|---:|---|---|
| 512 | 2.5196e-06 | 0.9999999999966951 | 8.2016e-05 | PASS | PASS |
| 1024 | 1.4125e-05 | 0.9999999999039267 | 1.5765e-04 | PASS | PASS |
| Cache 496+16 | 1.1249e-06 | 0.9999999999992407 | 3.8624e-05 | PASS | PASS |

- FP32 generation: **6/6**
- Decode trace count: **1**
- Load: **2.342 s**
- Host RSS peak: **8.550 GB**
- Chip 0 HBM after load: **2.015 GB**
- Chip 0 peak HBM: **3.743 GB**
- Chips 1-7: **27 KB each** (idle baseline)
- Total elapsed: **673.574 s**

| Phase | Warm prefill 512 / 1024 | Warm decode | Generation |
|---|---:|---:|---:|
| FP32 | 29.67 / 100.13 ms | 3.40 ms/token | 6/6 |
| BF16 | 37.64 / 75.77 ms | **3.96 ms/token** | **5/6** |

The TP=1 BF16 warm decode is **3.96 ms/token**, versus **5.76 ms/token** on
TP=8 (1.46x lower latency). The BF16 `fa_sentence` prompt still shifts at
zero-indexed generated position 8; the other five prompts match. The per-step
top-1/top-2 margin is not stored in this artifact, so it is not claimed here.
FP32 remains 6/6.

The TP=1 run places all weights on chip 0; chips 1-7 remain at the 27 KB
runtime baseline. The 2.015 GB after-load footprint includes runtime/allocator
overhead beyond the 1.50 GB stored text payload.

## Installation and environment

### A. Kaggle TPU v5e-8 (preserve the image JAX stack)

The Kaggle TPU image already provides a matched `jax` / `jaxlib` / `libtpu`.
**Do not reinstall or upgrade them.** Add only missing lightweight readers with
`--no-deps` so pip cannot replace the TPU stack:

```bash
python -m pip install --no-deps -q safetensors
```

The drivers use the image's `numpy`, `transformers`, `huggingface_hub`, and
`tokenizers`. If one of those is missing, install that specific package with
`--no-deps` only after checking that it is absent.

### B. Clean Google Cloud TPU VM

Install the JAX TPU build that matches the VM image using the official JAX TPU
installation instructions. Then install the lightweight runtime and reference
dependencies:

```bash
python -m pip install -U safetensors numpy transformers sentencepiece huggingface_hub
python -m pip install -U torch --index-url https://download.pytorch.org/whl/cpu
```

`torch` is not used by the TPU forward path. It is required by the FP32
reference and by the safetensors BF16 reader used to compare against the
official Hugging Face modules. For a CUDA reference, install the CUDA torch
build instead.

## Quick start: reference -> TPU -> parity

`--ref-report` is optional for `run_tpu.py`. Omit it to build sequences from
`--text-cases` (default `kaggle/latest/text_acceptance.json`) and run the TPU
path standalone. For a parity verdict, generate the reference first and pass
its report to both the TPU run and the comparator.

```bash
export WORK=./work
mkdir -p "$WORK"

# 1. FP32 PyTorch reference (GPU or CPU)
python -B kaggle/v1_1/run_ref.py \
  --model-id Qwen/Qwen3.5-0.8B \
  --revision 2fc06364715b967f1860aea9cf38778875588b17 \
  --output "$WORK/ref_08b" \
  --output-prefix ref_08b \
  --local-dir "$WORK/weights_08b"

# 2. TPU run (TP=8 on v5e-8; use --tp 1 for the single-chip path)
python -B kaggle/v1_1/run_tpu.py \
  --model-id Qwen/Qwen3.5-0.8B \
  --revision 2fc06364715b967f1860aea9cf38778875588b17 \
  --tp 8 \
  --ref-report "$WORK/ref_08b/ref_08b_report.json" \
  --output "$WORK/tpu_08b" \
  --output-prefix tpu_08b \
  --local-dir "$WORK/weights_08b"

# 3. Fail-closed parity verdict
python -B kaggle/v1_1/compare_parity.py \
  --model-id Qwen/Qwen3.5-0.8B \
  --revision 2fc06364715b967f1860aea9cf38778875588b17 \
  --ref-report "$WORK/ref_08b/ref_08b_report.json" \
  --ref-logits "$WORK/ref_08b/ref_08b_logits.npz" \
  --tpu-report "$WORK/tpu_08b/tpu_08b_report.json" \
  --tpu-logits "$WORK/tpu_08b/tpu_08b_logits.npz" \
  --output "$WORK/parity_08b.json"
```

The three stable entry points are:

- `kaggle/v1_1/run_ref.py` -> `run_9b_ref.main()`
- `kaggle/v1_1/run_tpu.py` -> `run_9b_tpu.main()`
- `kaggle/v1_1/compare_parity.py` -> `compare_9b_parity.main()`

Each wrapper only fixes import resolution and delegates; the underlying drivers
remain the source of truth.

## Artifacts and provenance

- **Verified engine code:** `8660f98...` (the `--tp` subset fix). The v1.1
  TP=8 runs (9B / 4B / 2B / 0.8B) were verified on `96ced2d`; `8660f98` changes
  only device selection, so the math, sharding, loader, and comparator are
  identical.
- **Frozen v1.0 27B snapshot:** `kaggle/latest/`, with `SHA256SUMS` preserved
  at 24/24 OK.
- **Benchmark artifacts:** reports, logits, manifests, and parity JSON are
  published in the unified Hugging Face Dataset
  [`ChukarAI/qwen-hybrid-jax-tpu-benchmarks`](https://huggingface.co/datasets/ChukarAI/qwen-hybrid-jax-tpu-benchmarks).
  No weightless "model" repositories are used.
- **Weights:** stay in the official Qwen Hugging Face repositories at the
  revisions pinned in the compatibility matrix.

## Methodology

This port was built with human-supervised agentic systems engineering. An
engineer specified the milestones, gates, and stop-on-failure policy; AI agents
executed reconnaissance, implementation, and verification. Every claimed number
is backed by a report or logits artifact, and failures are reported as-is.

## Known limitations and non-claims

- Batch size is 1 and decoding is greedy. Sampling, speculative decoding, and
  continuous batching are out of scope.
- v1.1 parity is validated at 512 and 1024 positions with a 16-step warm
  decode. The v1.0 4K P1 run still fails the strict top-5 gate (4094/4096; both
  misses are rank-5/6 near-ties). v1.1 does not claim a 4K top-5 pass.
- 27B production BF16 is not claimed; v1.0 is FP32-only. The 3.6-27B and
  3.5-27B rows are config/tensor-layout verified, not hardware-validated.
- The 0.8B TP=1 path is validated: FP32 6/6, BF16 5/6 with the same
  `fa_sentence` near-tie shift, 3.96 ms/token warm decode, and chip 0-only
  residency. The per-step BF16 margin for the TP=1 run is not recorded.
- Vision and MTP tensors are excluded from the text path. Vision is `v1.2.0`;
  MoE is `v2.0.0`.

## Roadmap

- `v1.2.0` - Vision (multimodal) support.
- `v2.0.0` - MoE family support.

## License

Apache-2.0. See [`LICENSE`](LICENSE).

The Qwen models are copyright the Qwen team and are subject to their model
licenses. GDN kernels are adapted from Google MaxText (Apache-2.0, commit
`97273dd`) and cross-validated against the official torch chunked delta rule.
