# 09 — Kaggle "403" Root Cause: Geo-Restricted Egress IP

Diagnosed 2026-11-17/19. The recurring "account-wide 403" was **not** an
account, credential, or Kaggle-outage problem. It was the region-restricted
direct egress IP being geo-blocked at Google's API edge whenever the VPN was
off or bypassing Kaggle domains.

## Symptom

- `kaggle kernels status …` → "Cannot access kernel … (Permission
  'kernels.get' was denied)".
- `kaggle kernels list --mine` → "403 Client Error: Forbidden …
  ListKernels".
- `kaggle kernels push` → "403 … SaveKernel".
- Intermittent: appeared to "self-recover" repeatedly.

## Evidence chain

1. **Unauthenticated probe still 403.** `curl
   https://api.kaggle.com/v1/kernels.KernelsApiService/ListKernels` with no
   credentials returned a Google-edge HTML page:
   ```
   HTTP/1.1 403 Forbidden
   <h1>Error: Forbidden</h1>
   <h2>Your client does not have permission to get URL
       /v1/kernels.KernelsApiService/ListKernels from this server.</h2>
   ```
   The request is rejected *before* authentication → not a credential issue.
2. **Same Google-style 403 from other Google-fronted hosts** in the same
   window: `ipinfo.io/json`, `ifconfig.me/ip` returned the identical error
   template.
3. **Selective reachability at the same moment:**
   | Host | Status |
   |---|---|
   | www.google.com | 200 |
   | www.kaggle.com | 200 |
   | huggingface.co | 200 |
   | api.kaggle.com | 403 |
   Only the Google **API** edge refused the IP; CDN-cached sites worked.
4. **Egress IP geolocation** (ipify + ident.me agreed; ipwho.is lookup):
   | Field | Value |
   |---|---|
   | IP | <REDACTED_IP> |
   | Region | <LOCAL_REGION> (region-restricted) |
   | ASN | <LOCAL_ASN> |
   | ISP/Org | <LOCAL_ISP> |
   | Timezone | <LOCAL_TZ> |
   Traffic was going **direct** via the local ISP, not through the VPN.
5. **DNS filtering on the direct route:** `ip-api.com` failed to resolve
   (`Could not resolve host`).
6. **Correlation:** every successful Kaggle operation (dataset upload, TPU
   run, log downloads, v2/v3 pushes) occurred on a non-restricted VPN exit;
   every 403 wave matched the region-restricted direct route. Multi-GB
   download aborts (TCP 10053) also correlate with that route's interference
   with Google IPs.

## Why the CLI message was misleading

The Kaggle CLI maps any 401/403 from `list_kernel_session_output` /
`kernels.get` to "Permission 'kernels.get' was denied … wrong kernel slug …
private notebook." That text suggests an account/slug problem; the real cause
was an IP-level edge block independent of authentication.

## Fix

Enable the VPN with a **non-restricted exit**, ideally system-wide/TUN mode,
or add `api.kaggle.com`, `*.kaggle.com`, and `storage.googleapis.com` to its
proxied domains (no direct/bypass rules). No local SOCKS/HTTP proxy ports were
listening at diagnosis time (VPN off or TUN-only).

## Operational rule adopted

- A Kaggle 403 now means "check the VPN egress route," **not** "rotate
  credentials."
- Never retry with alternative credentials or inspect secret files over this
  403.
- Diagnose quickly with `curl -s https://api.ipify.org` + an ipwho.is
  geolocation; if the lookup shows the region-restricted egress, the route is
  direct.
- A single delayed recheck is fine; no retry loops.

## Security constraints honored

No credential contents were read, printed, hashed, logged, or transmitted.
Only the configured local CLI credential was used. Diagnostic geo-IP lookups
used public echo services (no secrets sent).