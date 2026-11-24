"""M3.1 streaming safetensors loader — peak host RAM bounded by ONE shard (~3 GB).

This loader processes ONE safetensors shard at a time and converts each tensor
directly to a JAX array that preserves its BF16 or FP32 dtype, sharded across
the available TPU devices. We never
materialise a full state-dict in host RAM. This avoids the v4 failure mode where
`sglang-jax` Engine() tries to deserialise all 55.6 GB into a single host dict
before sharding.

Sharding rule (TP=8, v5e-8):
  * Norms / A_log / dt_bias / small (HID,) and (DV,) tensors   -> REPLICATED
  * conv1d.weight (C,1,4)                                       -> REPLICATED (C small)
  * Row-parallel Linear weights (out, in)                       -> axis 0 split (output dim)
  * Embedding (V, HID)                                           -> axis 0 split (vocab dim)
  * lm_head (HID, V)                                             -> axis 1 split (vocab dim)

Each weight is sharded by `jax.device_put(..., NamedSharding(mesh, P(...)))`,
which streams it directly to the TPU HBM in one shot — the CPU-side array is
freed immediately afterwards. Peak host RSS is therefore ~ 1 shard size
(<= 3.97 GB for the largest), not the full 55.6 GB.

Output: a dict of jax.Array leaves (NOT a nested per-layer dict — we just
return a flat {tensor_name: jax.Array} so the consumer can dispatch each into
a pytree structure without intermediate copies).
"""
import gc
import json
import os
import time

import torch

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec, SingleDeviceSharding
from safetensors import safe_open

LAYER_PREFIX = "model.language_model.layers."
VISUAL_PREFIX = "model.visual."
MTP_PREFIX = "mtp."

# Tensor names that are small / activation-shape — replicated across all devices.
REPLICATED_NAMES = {
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "linear_attn.A_log",
    "linear_attn.dt_bias",
    "linear_attn.norm.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
}

# HF row -> JAX column: HF stores Linear weights as (out, in). Our `qwen35_jax`
# layers expect (in, out) (they do `W.T`). For sharding we want the *output* dim
# split (so each device computes a different slice of the output). For a HF
# (out, in) tensor that means split axis 0. We also need to transpose the
# tensor; we'll do that in the consumer. So the loader only needs to know:
#   - the HF source shape
#   - the target PartitionSpec on the JAX side (transposed).

# Names of tensors that are LM-head / embedding style (split on the row axis
# of the HF (V, HID) layout — the "output/vocab" axis).
EMBED_LIKE_SUFFIX = "embed_tokens.weight"
LM_HEAD_NAME = "lm_head.weight"


def host_rss_gb():
  """Best-effort read of host RSS in GB (Linux /proc)."""
  try:
    with open("/proc/self/status") as f:
      for line in f:
        if line.startswith("VmRSS:"):
          return int(line.split()[1]) / 1024 / 1024
  except Exception:
    pass
  return -1.0


def tpu_mem_gb():
  """Best-effort per-device TPU HBM (peak stats)."""
  try:
    stats = jax.devices()[0].memory_stats()
    peak = stats.get("peak_bytes_in_use", 0) / 1e9
    cur = stats.get("bytes_in_use", 0) / 1e9
    return cur, peak
  except Exception:
    return -1.0, -1.0


def _sharding_for(name: str, hf_shape: tuple, mesh: Mesh,
                  kv_heads: int = None, tp: int = None):
  """Return the (PartitionSpec) for a tensor given its HF safetensors shape.

  IMPORTANT: we DO NOT transpose Linear weights in the loader. The consumer
  (qwen35_jax) expects HF format `(out, in)` and applies `W.T` itself. So we
  shard on the original HF layout.

  Sharding rule (TP = mesh size):
    * Norms / A_log / dt_bias / rank-1 tensors                 -> REPLICATED
    * conv1d.weight (C, 1, K)                                  -> REPLICATED
    * Full-attention k_proj/v_proj when (kv_heads % tp != 0)   -> REPLICATED
      (KV heads cannot split evenly; replicating avoids half-head shards)
    * Other Linear weights (out, in) with out >= tp            -> axis 0 split
      (output-dim sharded; consumer does W.T so the split stays on the output
      side of the matmul)
    * Embedding (V, HID)                                         -> axis 0 split
    * lm_head (HID, V), already transposed by the loader         -> axis 1 split
  """
  if name.endswith(EMBED_LIKE_SUFFIX):
    return NamedSharding(mesh, PartitionSpec("tp", None))
  if name == LM_HEAD_NAME:
    return NamedSharding(mesh, PartitionSpec(None, "tp"))
  is_kv_proj = name.endswith("self_attn.k_proj.weight") or name.endswith(
      "self_attn.v_proj.weight")
  if is_kv_proj and kv_heads is not None and tp is not None and kv_heads % tp != 0:
    # KV heads do not divide the mesh: keep the whole projection replicated.
    return NamedSharding(mesh, PartitionSpec())
  if name.endswith(".weight") and len(hf_shape) == 2 and hf_shape[0] >= (tp or 8):
    # Linear weight: HF (out, in); split axis 0 (output dim) over TP devices.
    return NamedSharding(mesh, PartitionSpec("tp", None))
  if name.endswith(".weight") and len(hf_shape) == 3:
    # conv1d (C, 1, 4) — replicate, it's small.
    return NamedSharding(mesh, PartitionSpec())
  if name.endswith(".weight") and len(hf_shape) == 1:
    return NamedSharding(mesh, PartitionSpec())
  # catch-all: replicate
  return NamedSharding(mesh, PartitionSpec())


def stream_load(
    shards_dir: str,
    index_path: str,
    mesh: Mesh,
    verbose: bool = True,
    progress_every: int = 1,
    kv_heads: int = None,
    tp: int = None,
):
  """Stream-load all non-visual, non-MTP (text-path) tensors.

  Uses the safetensors index when present, otherwise falls back to an
  unindexed ``model.safetensors`` single-shard checkpoint. BF16 values retain
  their exact bit pattern; FP32 values remain FP32 with their original shape.

  Per-shard behaviour:
    1. open ONE safetensors file (mmap)
    2. iterate over keys in this shard, skip visual/mtp
    3. for each text tensor:
         a. read numpy (mmap — no host copy)
         b. preserve BF16 bits or FP32 values
         c. device_put with the sharding spec — this is the only copy that lives
            briefly in host RAM, then it streams to TPU
         d. immediately `del` the numpy
    4. close the safetensors file
    5. gc.collect()
  """
  if os.path.exists(index_path):
    with open(index_path) as f:
      idx = json.load(f)
    weight_map = idx["weight_map"]
    total_size = idx["metadata"]["total_size"]
    if verbose:
      print(f"[loader] index: {len(weight_map)} tensors, "
            f"{total_size/1e9:.2f} GB total, "
            f"{len(set(weight_map.values()))} shards", flush=True)
  else:
    shard = "model.safetensors"
    shard_path = os.path.join(shards_dir, shard)
    if not os.path.isfile(shard_path):
      raise FileNotFoundError(
          f"neither index {index_path} nor single-shard {shard_path} exists")
    with safe_open(shard_path, framework="pt", device="cpu") as f:
      weight_map = {name: shard for name in f.keys()}
    total_size = os.path.getsize(shard_path)
    if verbose:
      print(f"[loader] single-shard fallback: {len(weight_map)} tensors, "
            f"{total_size/1e9:.2f} GB total", flush=True)

  # Filter to text-only
  text_names = sorted(
      k for k in weight_map
      if not k.startswith(VISUAL_PREFIX) and not k.startswith(MTP_PREFIX)
  )
  if verbose:
    print(f"[loader] selected {len(text_names)} text tensors "
          f"({(len(text_names)/len(weight_map))*100:.1f}% of inventory)", flush=True)

  # Group by shard
  by_shard: dict[str, list[str]] = {}
  for name in text_names:
    by_shard.setdefault(weight_map[name], []).append(name)
  def _shard_sort_key(s):
    # "model-00007-of-00018.safetensors" -> 7
    # "s0.safetensors" -> 0
    import re
    m = re.search(r"(\d+)", s)
    return int(m.group(1)) if m else 0
  shard_names = sorted(by_shard.keys(), key=_shard_sort_key)
  if verbose:
    print(f"[loader] plan: {len(shard_names)} shards to process", flush=True)

  loaded: dict[str, jax.Array] = {}
  peak_rss = host_rss_gb()
  t0 = time.time()
  for si, shard in enumerate(shard_names, 1):
    shard_path = os.path.join(shards_dir, shard)
    shard_size_gb = os.path.getsize(shard_path) / 1e9
    n_tensors = len(by_shard[shard])
    if verbose:
      print(f"\n[loader] === shard {si}/{len(shard_names)}: {shard} "
            f"({shard_size_gb:.2f} GB, {n_tensors} text tensors) ===", flush=True)
      print(f"[loader] host RSS before: {host_rss_gb():.2f} GB", flush=True)

    t_shard = time.time()
    with safe_open(shard_path, framework="pt", device="cpu") as f:
      file_keys = set(f.keys())
      for ti, name in enumerate(by_shard[shard], 1):
        if name not in file_keys:
          raise RuntimeError(f"{name} not in {shard}")
        t = f.get_tensor(name)              # torch tensor on CPU, mmap'd
        source_dtype = t.dtype
        if source_dtype == torch_bfloat16():
          np_arr = t.view(torch.uint16).numpy()
        elif source_dtype == torch.float32:
          np_arr = t.detach().cpu().numpy()
        else:
          raise TypeError(
              f"unsupported tensor dtype {source_dtype} for {name}")
        del t
        # Build sharding spec from the consumer layout. lm_head is transposed
        # here; all other Linear weights remain in HF (out, in) layout.
        if _needs_transpose_for_consumer(name, np_arr.shape):
          np_arr = np.ascontiguousarray(np_arr.T)
        spec = _sharding_for(name, np_arr.shape, mesh, kv_heads=kv_heads, tp=tp)
        if source_dtype == torch_bfloat16():
          host_array = jnp.asarray(np_arr).view(jnp.uint16).view(jnp.bfloat16)
        else:
          host_array = jnp.asarray(np_arr, dtype=jnp.float32)
        jax_arr = jax.device_put(host_array, spec)
        loaded[name] = jax_arr
        del host_array, np_arr
        if verbose and (ti % progress_every == 0 or ti == n_tensors):
          cur_rss = host_rss_gb()
          peak_rss = max(peak_rss, cur_rss)
          print(f"[loader]   [{ti:3d}/{n_tensors}] {name} {tuple(jax_arr.shape)} "
                f"dtype={jax_arr.dtype}  RSS={cur_rss:.2f}GB", flush=True)
    # Drop the file handle and force memory release
    gc.collect()
    if verbose:
      cur_rss = host_rss_gb()
      peak_rss = max(peak_rss, cur_rss)
      tpu_cur, tpu_peak = tpu_mem_gb()
      print(f"[loader] shard {si} done in {time.time()-t_shard:.1f}s; "
            f"RSS now {cur_rss:.2f} GB  TPU HBM now/peak {tpu_cur:.2f}/{tpu_peak:.2f} GB",
            flush=True)

  if verbose:
    print(f"\n[loader] DONE: {len(loaded)} tensors in {time.time()-t0:.1f}s; "
          f"peak host RSS observed {peak_rss:.2f} GB", flush=True)
  return loaded, peak_rss


def _needs_transpose_for_consumer(name: str, hf_shape: tuple) -> bool:
  """True if the consumer (qwen35_jax / qwen38_model) wants a transposed layout
  compared to the HF safetensors shape.

  IMPORTANT: the consumer expects HF format (out, in) for Linear weights and
  does `W.T` itself. So we do NOT transpose Linear weights.

  Exceptions:
    * lm_head: consumer does `hs @ lm_head` with lm_head expected as (HID, V).
      HF stores it as (V, HID). So we DO transpose.
    * embed_tokens: consumer does `params['embed'][ids]` which requires
      (V, HID). HF stores it as (V, HID). We DO NOT transpose.
  """
  # Embedding: keep HF (V, HID).
  if name.endswith(EMBED_LIKE_SUFFIX):
    return False
  # LM head: HF (V, HID); consumer wants (HID, V) for hs @ lm_head.
  if name == LM_HEAD_NAME:
    return True
  # Linears: HF (out, in); consumer does x @ W.T — keep HF format.
  if name.endswith(".weight") and len(hf_shape) == 2:
    return False
  # Bias-like or rank-1 / rank-3: no transpose.
  return False


# Lazy import (kept for API compatibility; torch is already imported above)
def torch_bfloat16():
  return torch.bfloat16
