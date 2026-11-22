# Qwen3.8-27B JAX/TPU Port — Report Archive

Comprehensive record of the P0 source freeze and the P1 4K FP32 parity
campaign, including every run report, every failure diagnosis, and the
infrastructure problems encountered along the way. Compiled 2026-11-20.

> **Headline status (FINAL, 2026-11-21):** the TPU 4K run passed all execution
> gates; the FP32 reference completed on attempt v3; the local comparison
> produced a strict **FAIL** — `accepted = false`, exit 1 — **solely on the
> top-5 gate (4094/4096)**, with top-1 4096/4096, mrel 1.0082e-4 and cosine
> 0.9999999006. The two top-5 misses are rank-5/6 near-tie swaps, and the
> 0.9572 max error is a mid-rank offset rooted in the 64-layer backbone, not
> lm_head. See
> [13_p1_final_verdict_and_forensics.md](13_p1_final_verdict_and_forensics.md).
> No parity claim beyond the recorded gates is made.

## How to read this archive

| File | Contents |
|---|---|
| [01_timeline.md](01_timeline.md) | Chronological timeline, commits, and the full failure chain |
| [02_p0_freeze_provenance.md](02_p0_freeze_provenance.md) | P0 source freeze, provenance 15/15, evidence chain, non-claims |
| [03_model_architecture.md](03_model_architecture.md) | Verified Qwen3.8-27B architecture and checkpoint facts |
| [04_harness_contract_and_gates.md](04_harness_contract_and_gates.md) | 4K harness constants, pinned inputs, gates, fail-closed telemetry |
| [05_tpu_4k_run.md](05_tpu_4k_run.md) | TPU 4K run report: HBM, compiles, decode, stages, teardown crash |
| [06_reference_v1_torchvision_failure.md](06_reference_v1_torchvision_failure.md) | Reference attempt 1 — torchvision/torch ABI crash |
| [07_reference_v2_torchaudio_failure.md](07_reference_v2_torchaudio_failure.md) | Reference attempt 2 — torchaudio/torch ABI crash |
| [08_reference_v3_success.md](08_reference_v3_success.md) | Reference attempt 3 — successful FP32 reference, full report |
| [09_kaggle_403_geoblock_diagnosis.md](09_kaggle_403_geoblock_diagnosis.md) | Root cause of the recurring "403" — geo-restricted egress IP |
| [10_download_infrastructure.md](10_download_infrastructure.md) | CLI no-resume bug, IncompleteRead, resumable downloader, temp data loss |
| [11_parity_comparison_pending.md](11_parity_comparison_pending.md) | Comparison methodology, required report fields, pending verdict |
| [12_environment_credentials_ops.md](12_environment_credentials_ops.md) | Workstation, network, credential hygiene, Kaggle operational quirks |
| [13_p1_final_verdict_and_forensics.md](13_p1_final_verdict_and_forensics.md) | FINAL strict verdict (FAIL on top-5 4094/4096), 5-check forensics, RoPE precision check, generation-parity recovery verification |

## Primary source artifacts (authoritative)

- Repo: `<WORKSPACE>/Qwen3.8-27b-TPU`, branch `harness/4k-fp32`.
- P0 status: [`docs/status_2026-11-07.md`](../status_2026-11-07.md).
- Harness: `kaggle/4k_harness/{harness_contract.py, pinned_4k_inputs.json,
  run_4k_tpu.py, run_4k_reference.py, compare_4k.py, PLAN.md, reference_bundle/}`.
- Reference v3 report (downloaded, verified):
  `<WORKSPACE>/p1_outputs/ref_v3/run_4k_reference_report.json`.
- TPU report (re-downloaded and verified):
  `<WORKSPACE>/p1_outputs/tpu/run_4k_tpu_report.json`.
- Final comparison: `<WORKSPACE>/p1_outputs/comparison_4k.json`.
- Generation-parity recovery: `<WORKSPACE>/p1_outputs/generation_parity_archive/`
  (`tpu_report.json` SHA-256 `039dff4e…4f47`, `report.json`).
- Reference v2 failure logs: `<USER>/AppData/Local/Temp/p1ref_v2_logs.txt`.

## Standing constraints honored throughout P1

- `TPU_NEW_DISPATCH_COUNT = 0` after the single authorized TPU run.
- `TPU_RETRY_COUNT = 0` (no automatic reruns; every retry was user-approved).
- `PRODUCTION_NUMERICS_MODIFIED = NO` (only environment/setup-cell fixes).
- Stop-on-failure; no BF16 or 8K experiments started.
- Credentials never printed, hashed, logged, committed, or pasted into chat.