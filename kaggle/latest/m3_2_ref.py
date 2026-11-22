"""M3.2 numerical validation helpers (stabilization mode — NO new math).

Everything here REUSES the M2-validated metrics (_to_f64 / mrel_cos) and the
M2-validated comparison conventions:
  * gates on mean-relative + cosine (max-rel is informational only)
  * bf16 in, fp64 metric computation

Used by both the local pre-flight tests and the Kaggle M3.2 notebook cells.
"""
import numpy as np
import torch


def to_f64(x):
  """M2's validated bf16->f64 conversion (m2_kaggle._to_f64 verbatim)."""
  import ml_dtypes
  if isinstance(x, torch.Tensor):
    return x.float().double().cpu().numpy() if x.dtype == torch.bfloat16 else x.double().cpu().numpy()
  x = np.asarray(x)
  if x.dtype == np.uint16:
    x = x.view(ml_dtypes.bfloat16)
  if x.dtype == ml_dtypes.bfloat16:
    return x.astype(np.float32, copy=False).astype(np.float64)
  return x.astype(np.float64)


def mrel_cos(a, b):
  """M2's validated metric: (mean-relative diff, cosine) on flattened fp64 arrays."""
  a, b = to_f64(a).ravel(), to_f64(b).ravel()
  d = np.abs(a - b)
  mrel = float(d.mean() / (np.abs(b).mean() + 1e-30))
  c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
  return mrel, c


def cmp_print(name, a, b, mrel_gate=5e-3, cos_gate=0.999):
  """Print + gate one comparison using the M2 metric and M2 gates."""
  mrel, cos = mrel_cos(a, b)
  ok = (mrel < mrel_gate) and (cos > cos_gate)
  print(f"  {name:34s} mrel={mrel:.3e} cos={cos:.9f}  "
        f"{'PASS' if ok else 'FAIL'} (gates mrel<{mrel_gate:.0e} cos>{cos_gate})",
        flush=True)
  return ok, mrel, cos


def make_prompts(n=3, s=128, seed0=1234, vocab_lo=1024, vocab_hi=199999):
  """n distinct deterministic prompt sequences (1, S) int64.

  NOTE (audit correction): prompt0 is NOT the M3.1 FORWARD vector — the FORWARD
  cell uses e2_test_vectors.npz (a different generator), while this function
  uses numpy RandomState(seed0 + i*1000). All n prompts here are drawn from the
  same distribution (uniform [vocab_lo, vocab_hi)) as the M3.1 vector, which is
  what matters for the parity comparison: both models see IDENTICAL tokens.
  """
  out = []
  for i in range(n):
    rs = np.random.RandomState(seed0 + i * 1000)
    ids = rs.randint(vocab_lo, vocab_hi, size=(1, s), dtype=np.int64)
    out.append((f"prompt{i}_seed{seed0 + i * 1000}", ids))
  return out
