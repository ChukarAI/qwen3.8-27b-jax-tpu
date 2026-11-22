# 10 — Download Infrastructure: Problems and Fixes

Getting ~8.4 GB of logits/hidden outputs from Kaggle to the local machine
proved harder than running the model. Three distinct problems were solved.

## Problem 1 — Kaggle CLI has no resume (whole-file buffering)

`kaggle kernels output` (CLI 2.2.4) downloads each file like this
(`kaggle_api_extended.py:6714`):

```python
download_response = requests.get(item.url, stream=True)
if force or self.download_needed(download_response, outfile, quiet):
    with open(outfile, "wb") as out:
        out.write(download_response.content)   # buffers ENTIRE file in RAM
```

`download_response.content` reads the whole body into memory; any mid-stream
reset raises and the **entire file fails**, restarting from zero on retry.
On the restricted direct/VPN route, 254 MB streams reset frequently:

```
('Connection broken: IncompleteRead(80553043 bytes read, 173726765 more
expected)', IncompleteRead(...))
```

The CLI also **exits 0 on partial/broken transfers**, so exit code cannot be
trusted; every file's size/shape must be verified independently.

## Problem 2 — Windows Temp cleanup deleted verified data

Between 2026-11-17 and 2026-11-19, Windows Temp cleanup deleted:
- all `p1*` kernel staging directories, and
- the verified local TPU archive `Temp/p1_tpu_out/4k_out` (16/16 hash-verified
  chunks + hidden + report).

The outputs are safe on Kaggle's side (kernel output persists). Recovery:
- Re-download to a **durable** path: `<WORKSPACE>/p1_outputs/` (not Temp).
- Recover exact pushed notebooks with `kaggle kernels pull <kernel> -p <dir>`
  (used as the diff baseline for the v3 fix).

## The fix — resumable Range downloader

`<WORKSPACE>/p1_outputs/resumable_download.py`. Mechanism:

1. Authenticate with `KaggleApi().authenticate()` (class is `KaggleApi`, **not**
   `KaggleApiExtended`; module `kaggle.api.kaggle_api_extended`).
2. List per-file signed URLs via
   `build_kaggle_client()` → `kernels.kernels_api_client.list_kernel_session_output(req)`.
   Request fields: `user_name`, `kernel_slug`, `page_size`, `page_token`,
   `version_label`. Response `files[]` have only `file_name` and `url` (no
   size). Module: `kagglesdk.kernels.types.kernels_api_service`.
3. Download each URL with HTTP `Range: bytes=<have>-`:
   - 206 → append (`ab`), total from `Content-Range: .../<total>`.
   - 200 → restart (`wb`), total from `Content-Length`.
   - 400/401/403 → URL expired; re-list once to refresh.
   - network exception → retry from current on-disk size.
4. **Flush after every 1 MiB chunk** so disk size always equals true progress.
5. Verify each `.npy` with a **full** `np.load` (shape + dtype float32).
   `mmap_mode='r'` reads only the header and would accept a truncated file —
   do not use it for verification.

### Range support confirmed empirically

```
Range bytes=0-1048575      -> 206  Content-Range bytes 0-1048575/254279808
Range bytes=1048576-2097151-> 206  Content-Range bytes 1048576-2097151/254279808
FULL (no Range)            -> 200  Content-Length 254279808
```

Total 254,279,808 B = 256×248320×4 (254,279,680) + 128-byte npy header.

### Two bugs found and fixed during development

- **Silent hang:** the first version re-called the listing API on *every*
  retry; that SDK call has no timeout and hung indefinitely on a flaky
  connection (0 bytes for ~12 min, no retry logged). Fix: list once per kernel,
  cache URLs, refresh only on expiry; `requests` timeout `(20, 60)`.
- **Buffering artifact:** writes flushed only every 50 MiB meant disk size
  lagged the in-memory counter, so a reset appeared to "lose" progress (file
  showed 0 bytes after a 198 MiB attempt). Fix: flush every chunk. After the
  fix, progress is monotonic across resets (observed 118→122→150→200→254 MiB
  on one chunk over 29 retries, then `OK … 254279808 bytes`).

## Durable output layout (flat under each run dir)

The downloader strips the Kaggle working-dir prefix, so:

```
<WORKSPACE>/p1_outputs/ref_v3/
    run_4k_reference_report.json
    reference_hidden_4096.npy
    reference_logits/logits_0000_0256.npy … logits_3840_4096.npy
<WORKSPACE>/p1_outputs/tpu/
    run_4k_tpu_report.json
    hidden_4096.npy
    tpu_logits/logits_0000_0256.npy … logits_3840_4096.npy
```

These map directly to `compare_4k.py --reference-run …/ref_v3 --tpu-run …/tpu`.
(The earlier CLI download created a redundant `4k_ref/` subfolder; the
resumable layout above is the one used for comparison.)

## Earlier successful approach (for reference)

Before the resumable downloader, small `--file-pattern` batches (2 chunks ≈
508 MB) with `-o` force eventually pulled all 16 TPU chunks reliably; a single
multi-GB stream was not reliable. The resumable downloader supersedes this.

## Local environment for comparison

- Python 3.14, numpy 2.5.0 available locally.
- `compare_4k.py` streams chunks in float64 accumulators; peak local RAM per
  chunk pair ~1 GB — fine on the 17 GB workstation.