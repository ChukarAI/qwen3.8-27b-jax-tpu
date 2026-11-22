# 05 — TPU 4K Run Report

Kernel `gerahoun/qwen38-4k-p1`, version 2 (mount-agnostic bootstrap).
Authoritative source: `run_4k_tpu_report.json` (159,945 bytes), re-fetched to
`<WORKSPACE>/p1_outputs/tpu/run_4k_tpu_report.json` on 2026-11-20. The
earlier verified local copy (hash-verified 16/16 chunks) was deleted by
Windows Temp cleanup; values below are read directly from the re-fetched JSON.

## Identity and status

| Field | Value |
|---|---|
| status | `MEASUREMENTS_COMPLETE` |
| started_at_utc | `2026-11-13T01:51:15.503981+00:00` |
| model_id | `Qwen/Qwen3.8-27B` |
| revision | `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` |
| mode | FP32 activations/caches, BF16 stored matrices, highest matmul precision |
| scope | 4K diagnostic parity harness; prepared in P0, not executed |
| elapsed_s | 4226.881737067 |
| input | length 4096, batch 1, ids_sha256 `f725f2ebd38af563156825beaa89d8f25f5610245b867949ee95d7d40c46ab52` |
| chunk_count | 16 |

## Environment

| Field | Value |
|---|---|
| JAX | **0.11.0** (note: P0 context-profile run used 0.10.2) |
| Devices | 8 × `TPU v5 lite` |
| host_rss_start_gb | 6.533271789550781 |
| compile_budget_s | 1200.0 |
| hbm_gate_bytes | 15,500,000,000 |
| per-chip bytes_limit | 16,909,332,480 |

## Gates (all green)

```
decode_trace_pass = True
hbm_pass          = True
compile_pass      = True
mrel_less_than    = 0.005
cosine_greater_than = 0.999
top1_all_positions_match = True
top5_all_positions_match = True
peak_hbm_gb_less_than = 15.5
```

(The mrel/cosine/top-1/top-5 entries are the gate *definitions*; their actual
pass/fail is determined by `compare_4k.py` against the reference — pending.)

## Compiles (3, exact order, all ≤ 1200 s)

| Label | Seconds |
|---|---:|
| prefill_4096_hidden_cache | 590.0155233580003 |
| lm_head_chunk_256 | 2.538096867000604 |
| decode_step_capacity_4128 | 308.41856163399916 |

## Decode (8 steps, exactly 1 trace)

| Step | Seconds |
|---|---:|
| 0 | 0.12295308499960811 |
| 1 | 0.030381765000129235 |
| 2 | 0.029752197000561864 |
| 3 | 0.02959600599933765 |
| 4 | 0.029525187000217556 |
| 5 | 0.02958375599973806 |
| 6 | 0.029575857000054384 |
| 7 | 0.029404867000266677 |

`trace_count = 1` (no retrace; fixed-capacity cache reused one executable).

## Load and prefill

| Field | Value |
|---|---|
| load.seconds | 830.2060254539997 |
| load.host_rss_peak_gb | 11.19278335571289 |
| load.memory.live_arrays | 851 |
| load.memory.live_bytes | 53,791,996,928 |
| prefill.seconds | 1.2003223559995604 |
| prefill.hidden_shape | [1, 4096, 5120] |
| prefill.hidden_dtype | float32 |

## HBM — per-chip maxima (the eight required measurements)

Maximum `peak_bytes_in_use` across all 26 stages + final snapshot:

| Chip | Max peak bytes | GB (decimal) | < 15.5 GB? |
|---|---:|---:|---|
| 0 | 15,315,069,440 | 15.3151 | yes |
| 1 | 8,551,954,944 | 8.5520 | yes |
| 2 | 8,551,954,944 | 8.5520 | yes |
| 3 | 8,551,954,944 | 8.5520 | yes |
| 4 | 8,551,954,944 | 8.5520 | yes |
| 5 | 8,551,954,944 | 8.5520 | yes |
| 6 | 8,551,954,944 | 8.5520 | yes |
| 7 | 8,551,954,944 | 8.5520 | yes |

Global max = **15,315,069,440 B (chip 0) < 15,500,000,000 B** → HBM gate passes
with ~185 MB headroom on the hottest chip.

Nuance: chip 0's peak (15.315 GB) occurs at/after load while its steady
`bytes_in_use` is 7,026,853,888 B; chips 1–7 after-load peak is 7,025,586,688 B
but their run-wide max rises to 8,551,954,944 B (final snapshot). The
after-load `largest_alloc_size` on chip 0 is 2,542,796,800 B (a full
`(4096,248320)`-scale transient buffer), explaining chip 0's higher peak.

## Stages (26, exact order — verified)

```
after_load, after_prefill,
after_lm_head_chunk_{0,256,512,768,1024,1280,1536,1792,2048,2304,2560,2816,3072,3328,3584,3840},
after_decode_step_{0..7}
```

Each stage carries independent `peak_bytes_in_use` for all 8 devices;
`peak_hbm_bytes == max(device_peaks)` enforced by `compare_4k.py`.

## Logits chunks (16)

Each `(256, 248320)` float32, file size 254,279,808 B (254,279,680 data + 128
npy header). Example chunk 0: start 0, end 256, seconds 0.20204766599999857.
Hidden state `hidden_4096.npy` `(1,4096,5120)` float32 (83,886,208 B).

## The ERROR status (teardown crash, NOT a numerics failure)

The kernel reached `MEASUREMENTS_COMPLETE` and saved all outputs, then the
Kaggle TPU image's libtpu raised **SIGABRT at interpreter exit**. Because the
notebook used `subprocess.run(check=True)`, the non-zero exit marked the kernel
ERROR. Consequences:

- Outputs are valid (hash-verified 16/16 earlier; report gates all green).
- Kaggle rejects ERROR-state kernels as `kernel_sources` ("not valid kernel
  sources"), so the TPU outputs cannot be mounted into a compare kernel.
- This forced the **local comparison** path (download both output sets).

Recommended future fix (not applied; would need approval): tolerate the
post-success libtpu exit code in the TPU notebook wrapper so future TPU runs
end COMPLETE and remain mountable.

## Output inventory (Kaggle side, 18 files)

```
4k_out/run_4k_tpu_report.json
4k_out/hidden_4096.npy
4k_out/tpu_logits/logits_0000_0256.npy … logits_3840_4096.npy  (16)
```

(`tpu_chunk_manifest.json` was a *local* verification artifact from the earlier
download, not a kernel output; it is not in the Kaggle listing.)