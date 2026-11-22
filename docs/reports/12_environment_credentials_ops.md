# 12 — Environment, Credentials, and Kaggle Operational Notes

## Workstation (observed 2026-11-10/18)

| Item | Value |
|---|---|
| OS | Windows 10 x64 (10.0.19045) |
| Shell | Git Bash |
| Node | 24 |
| Docker | not installed |
| RAM | ~17.1 GB |
| Free on Q: | ~57 GB |
| Python | 3.14.6 at `C:\Python314` |
| pip user-site | `C:\Users\<USER>\AppData\Roaming\Python\Python314` |
| Local torch | 2.12.1+cpu |
| Local transformers | 5.16.1 |
| Local jax | 0.11.1 |
| Local numpy | 2.5.0 |
| Local safetensors | 0.8.0 |
| Build toolchain | PyInstaller 6.22.3, pywebview 6.2.1 + pythonnet 3.1.0, FastAPI 0.139, uvicorn 0.49 |
| GitHub CLI | `gh`, authenticated as WYSTAF |

**Implication:** the 17 GB / torch-2.12 local box cannot host the 4K FP32
reference (needs ≥32 GB host RAM and pinned torch 2.10.0). Reference runs go
to Kaggle. Local machine is used only for the lightweight float64 comparison
and verification.

## Network

- Underlying ISP: <LOCAL_ISP> (<LOCAL_REGION>, region-restricted). Direct
  egress IP observed <REDACTED_IP>.
- `api.telegram.org` ISP-blocked (`curl` 000).
- huggingface.co, Cloudflare, npm, PyPI reachable.
- Google **API** edge (api.kaggle.com, ipinfo.io, ifconfig.me) geo-blocks the
  region-restricted direct IP (403); www.kaggle.com / google.com /
  huggingface.co work.
  See [09](09_kaggle_403_geoblock_diagnosis.md).
- Large downloads to this machine are slow (>10 min/~1 GB) and abort
  mid-stream (Windows error 10053 / IncompleteRead). Small files fine.
  Resumable Range downloader required for multi-GB. See
  [10](10_download_infrastructure.md).
- VPN with a non-restricted exit is required for Kaggle API access and stable
  downloads.

## Credential hygiene rules (in force, verbatim intent)

- Do not read or print credential contents.
- Do not request the new token in chat or through an AI conversation.
- Use only credentials already configured securely in the local CLI
  environment.
- If rotation is not confirmed, do not make authenticated requests.
- If authentication fails, stop. Do not retry with alternative credentials or
  inspect secret files.
- Never ask the user to paste a token into chat.
- Never print, hash, decode, or log credential contents.
- Never reuse the exposed token.
- Never copy credentials into the project.
- Credentials must not be placed in notebooks, Git, or reports.

The previously exposed Kaggle token is treated as compromised; a rotated
credential is configured outside the repository. A Kaggle 403 is diagnosed as
a network/geo issue first, never as a reason to rotate or retry credentials.

## Kaggle operational quirks (CLI 2.2.4, account `gerahoun`)

- **TPU session cap:** "Maximum batch TPU session count of 1". A QUEUED kernel
  holds the slot; pushing a second TPU kernel is rejected until the first
  finishes. Plan TPU work sequentially.
- **Dataset mount path:** `/kaggle/input/datasets/<owner>/<slug>` — NOT
  `/kaggle/input/<slug>`. Bootstrap must search, not assume.
- **`datasets create` skips folders** by default; pack one tar.gz (Kaggle
  auto-extracts). Windows drive paths break its upload cache; run from a
  relative path.
- **`kernels output`** buffers whole files (no resume) and exits 0 on partial
  transfers; `--file-pattern <regex>` downloads subsets; `-o` forces
  overwrite; `-p <path>` sets the target dir. Verify every file independently.
- **`kernel_sources`** mounts another kernel's saved outputs ONLY if that
  producer ended COMPLETE; ERROR-state producers are rejected ("not valid
  kernel sources"). It mounts the producer's LATEST version, not a pinned one
  — record producer ref+version; don't re-push producers.
- **TPU VM host:** 396 GB RAM, Python 3.12, /tmp ~8.7 TB; 55.56 GB checkpoint
  download ~25–52 min depending on route. Good host for the CPU FP32 reference
  (no JAX needed). `enable_tpu: true` selects this host even for CPU-only work.
- **libtpu teardown crash:** the Kaggle TPU image raises SIGABRT at process
  exit AFTER successful completion; outputs valid but `subprocess.run(
  check=True)` fails the notebook → kernel ERROR. Tolerate post-success exit
  codes if COMPLETE/mountable status is desired.
- **Logs:** `kaggle kernels logs` returns a JSON array of stream entries;
  set `PYTHONIOENCODING=utf-8` to avoid cp1252 charmap errors; the CLI version
  warning precedes the JSON (strip to first `[{`).
- **Status:** grep stdout for `has status`; states seen: QUEUED, RUNNING,
  COMPLETE, ERROR.

## Project discipline (AGENTS.md highlights)

- Correctness over speed; never trade correctness for speed.
- Verify every external claim against actual source/config; prefer executable
  evidence.
- Failure reports must state WHAT FAILED / WHY / EVIDENCE / WHAT WAS TESTED /
  WHAT WAS RULED OUT / NEXT HYPOTHESIS / NEXT EXPERIMENT / EXPECTED RESOURCE
  COST.
- Do not repeatedly run an identical failing experiment.
- Never declare success because "the model generated text"; require
  architecture, checkpoint, numerical, and generation validation.
- Measure first, reuse second, implement third, optimize last.