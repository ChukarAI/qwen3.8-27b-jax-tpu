# 01 — Timeline and Failure Chain

All dates absolute. The git repository's recorded history begins at the P0
freeze (2026-11-07); earlier months of work predate this repo snapshot and are
not reconstructable from its commits.

## Commits (branch `harness/4k-fp32` / `main`)

| Date | Commit | Subject |
|---|---|---|
| 2026-11-07 | `4e8c4a4` | Freeze November 6 Qwen3.8-27B context-profile source snapshot |
| 2026-11-07 | `a8768bf` | Preserve byte-exact recovered payload in the freeze |
| 2026-11-07 | `d75b85f` | Record the byte-exact freeze commit in the status document |
| 2026-11-07 | `8fc0d04` | Prepare 4K FP32 parity harness without executing |
| 2026-11-07 | `1d5c339` | Harden 4K gates and vendor the manifest-pinned reference bundle |

`1d5c3397f14a0f9d9327211dce7478dffed69924` touched 12 files; 46 local tests
pass; reported `HARNESS_READY_FOR_FINAL_REVIEW`.

## Chronology

| Date | Event |
|---|---|
| 2026-11-06 | Proven Kaggle TPU run `gerahoun/qwen38-context-profile` reaches `MEASUREMENTS_COMPLETE` (512/1024 FP32 diagnostic). Basis of the P0 freeze. |
| 2026-11-07 | P0 freeze closed: provenance 15/15 byte-verified; status doc written; 4K harness prepared (not executed). |
| 2026-11-08 | User authorizes P1 execution ("Upload + TPU run"). Frozen payload uploaded as private Kaggle dataset `gerahoun/qwen38-4k-harness`. |
| 2026-11-08/13 | TPU kernel `gerahoun/qwen38-4k-p1` v1 fails (wrong dataset mount path assumption). v2 with mount-agnostic bootstrap reaches `MEASUREMENTS_COMPLETE`, all gates green; kernel ends ERROR only due to libtpu SIGABRT at process exit. |
| 2026-11-13/17 | TPU outputs downloaded in small batches and hash-verified 16/16 locally (later lost to Temp cleanup). |
| 2026-11-17 | Reference kernel `gerahoun/qwen38-4k-ref` v1 (CPU) ERROR: torchvision 0.23.0+cpu ABI conflict with torch 2.10.0+cpu. No reference outputs produced. Stop-on-failure invoked. |
| 2026-11-17 | User approves one-line torchvision fix. First push attempt blocked by Kaggle 403. |
| 2026-11-17 | 403 root-caused: region-restricted egress IP geo-block at Google API edge (not account/credentials). |
| 2026-11-19 | API recovered; reference v2 pushed (torchvision==0.25.0). v2 ERROR: torchaudio 2.8.0+cpu ABI conflict (same class, second library). |
| 2026-11-19 | User approves v3 (torchaudio==2.10.0 + fail-fast import check). v3 pushed. |
| 2026-11-20 | Reference v3 reaches COMPLETE / `MEASUREMENTS_COMPLETE`. Forward 1223.3 s; 16 chunks; RSS peak 22.0 GB. |
| 2026-11-20 | Local output download underway via resumable downloader; parity comparison pending. |

## The failure chain (why "it kept failing")

None of the failures were the model mathematics. In order:

1. **TPU v1 — mount path bug.** Bootstrap assumed `/kaggle/input/<slug>`;
   actual mount is `/kaggle/input/datasets/<owner>/<slug>`. Fixed with a
   search-based bootstrap in v2. Cost: one queued TPU session cycle.
2. **TPU v2 — libtpu teardown SIGABRT.** All measurements completed and gates
   passed; the Kaggle TPU image crashed the process *at interpreter exit*,
   after outputs were saved. Kernel marked ERROR. Consequence: ERROR kernels
   cannot be mounted via `kernel_sources`, forcing local comparison.
3. **Reference v1 — torchvision ABI.** Base-image torchvision 0.23.0+cpu was
   compiled for torch 2.8.0; setup installed torch 2.10.0+cpu. transformers
   5.16.1 imports torchvision via the loss/object-detection chain →
   `RuntimeError: operator torchvision::nms does not exist`. Crash after a
   52-minute weight download, before any forward pass.
4. **Reference v2 — torchaudio ABI.** torchvision fixed, but base-image
   torchaudio 2.8.0+cpu is likewise ABI-bound to torch 2.8.0. transformers
   imports torchaudio via `processing_utils → audio_utils` →
   `libtorchaudio.so: undefined symbol`. Crash after a 25-minute download.
   (The earlier claim that torchaudio was "unused by the import chain" was
   incorrect.)
5. **Kaggle 403 waves.** Intermittent account-wide-looking 403s were actually
   the region-restricted direct egress route being geo-blocked by Google's API
   edge whenever the VPN was off/bypassing. See
   [09_kaggle_403_geoblock_diagnosis.md](09_kaggle_403_geoblock_diagnosis.md).
6. **Download aborts.** Multi-GB streams reset (WinError 10053 /
   IncompleteRead) on the restricted direct/VPN route; the Kaggle CLI buffers
   whole files with no resume. Fixed with a Range-resumable downloader. See
   [10_download_infrastructure.md](10_download_infrastructure.md).
7. **Temp data loss.** Windows Temp cleanup deleted staging dirs and the
   verified local TPU archive between 2026-11-17 and 2026-11-19. Outputs are
   safe on Kaggle; re-download to a durable path required.

## Structural slow-downs (by design)

- Strict provenance and stop-on-first-failure serialize all work.
- Single Kaggle TPU session cap (a QUEUED kernel holds the slot).
- FP32 CPU reference on 2 threads is intentionally the slowest trustworthy
  configuration (hours per run).
- Each environment failure cost a full download cycle before crashing.