"""M3.1 — qwen38_model-compatible params builder + TPU forward runner.

Takes the flat {tensor_name: jax.Array} dict produced by m3_1_loader.stream_load
and re-packs it into the nested params pytree that qwen38_model expects:

  {
    'embed':        (V, HID)
    'final_norm':   (HID,)
    'lm_head':      (HID, V)  # transposed by the loader
    'layers': { i: {attr: tensor} }  # Layer Linear weights stay in HF (out, in)
  }

Then runs a real prefill forward on TPU and reports:
  - host RAM peak
  - TPU HBM peak
  - logits shape, dtype, finite-ness
  - greedy token id at the last position
  - a single-layer reference comparison against the CPU `qwen38_model` so we
    confirm the TPU-loaded weights produce the same numerical answer as the
    offline-validated CPU path (Gate G remains intact on TPU).

The runner is split into independent cells (download / load / pack / forward /
verify) so any failure is attributable.
"""
import collections
import gc
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

LAYER_PREFIX = "model.language_model.layers."
N_LAYERS = 64
FULL_INTERVAL = 4  # full attn at i%4 == 3

# Real Qwen3.8-27B text geometry
HID = 5120
VOCAB = 248320
N_LAYERS_REAL = 64
I_REAL = 17408  # MLP intermediate
H_K, H_V, D_K, D_V = 16, 48, 128, 128
Q_H, KV_H, HD = 24, 4, 256
RD = 64


# NamedTuple form of G — hashable so we can pass it as a static_argname to jit.
# The forward cell converts this back to a dict for qwen38_model.
G_NT = collections.namedtuple('G', [
    'B', 'S', 'HID', 'H_K', 'H_V', 'DK', 'DV',
    'KEY_DIM', 'VAL_DIM', 'CONV_DIM', 'REPEAT',
    'Q_H', 'KV_H', 'HD', 'RD', 'Q_OUT', 'Q_HEAD', 'KV_HEAD', 'CHUNK',
    'VOCAB', 'N_LAYERS', 'I', 'FULL_INTERVAL',
])


def layer_is_full(i: int) -> bool:
  return (i + 1) % FULL_INTERVAL == 0


def pack_params(flat: dict, verbose: bool = True):
  """Convert the flat {tensor_name: jax.Array} dict into the nested params pytree
  consumed by qwen38_model.prefill_logits.

  The loader passes layer Linear weights in their HF (out, in) layout — the
  consumer in qwen35_jax does `W.T` itself. We only transpose lm_head (HF
  (V, HID) -> consumer wants (HID, V)).
  """
  params = {"layers": {i: {} for i in range(N_LAYERS_REAL)}}
  # 1. layer tensors
  for i in range(N_LAYERS_REAL):
    for name, jax_arr in flat.items():
      if not name.startswith(LAYER_PREFIX):
        continue
      rest = name[len(LAYER_PREFIX):]
      li_str, _, attr = rest.partition(".")
      if int(li_str) != i:
        continue
      params["layers"][i][attr] = jax_arr
  # 2. embed / final_norm / lm_head
  for top in ("model.language_model.embed_tokens.weight",
              "model.language_model.norm.weight",
              "lm_head.weight"):
    if top not in flat:
      raise RuntimeError(f"missing top-level tensor {top}")
  params["embed"] = flat["model.language_model.embed_tokens.weight"]
  params["final_norm"] = flat["model.language_model.norm.weight"]
  params["lm_head"] = flat["lm_head.weight"]
  if verbose:
    n_per_layer = sum(len(v) for v in params["layers"].values())
    print(f"[pack] {n_per_layer} layer-tensor leaves across {N_LAYERS_REAL} layers; "
          f"embed {params['embed'].shape} lm_head {params['lm_head'].shape}", flush=True)
  return params


def get_G(S: int):
  """Geometry NamedTuple matching qwen35_jax.G_real + extras needed by qwen38_model.

  Returns a namedtuple (hashable, can be passed as static_argname to jax.jit).
  """
  Gd = G_NT(
      B=1, S=S, HID=HID,
      H_K=H_K, H_V=H_V, DK=D_K, DV=D_V,
      KEY_DIM=H_K * D_K, VAL_DIM=H_V * D_V,
      CONV_DIM=2 * H_K * D_K + H_V * D_V, REPEAT=H_V // H_K,
      Q_H=Q_H, KV_H=KV_H, HD=HD, RD=RD,
      Q_OUT=Q_H * HD * 2, Q_HEAD=HD, KV_HEAD=HD, CHUNK=64,
      VOCAB=VOCAB, N_LAYERS=N_LAYERS_REAL, I=I_REAL, FULL_INTERVAL=FULL_INTERVAL,
  )
  return Gd
