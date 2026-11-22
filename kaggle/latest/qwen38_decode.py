"""Autoregressive DECODE step for the standalone qwen38 model (1 token/step, carries cache).

After a prefill (qwen38_model.prefill_hidden) the cache holds, per layer:
  * GDN layers:      recurrent_state (B, H_V, D_K, D_V) fp32  +  conv_state (B, C, 4) bf16
  * full-attn layers: kv (K and V, (B, KV_H, S_so_far, HD) bf16) — appended each step
This module advances the model by ONE token given the cache, returning (new_logits, new_cache).
It reuses the validated single-token kernels (QJ.jax_gdn_decode) and a minimal full-attn
decode (1 query vs full KV, fp32 softmax) that mirrors the prefill attention exactly.

This is the offline component of the E7 (generation parity) driver; on TPU it becomes
jitted + sharded (see sharding_plan.md).
"""
import jax
import jax.numpy as jnp
import qwen35_jax as QJ


def make_cache(G, S_prefill):
  """Empty cache after a prefill of S_prefill tokens (states filled by prefill)."""
  B = G["B"]
  cache = {"gdn": {}, "kv": {}}
  for i in range(G["N_LAYERS"]):
    if QJ_layer_is_full(i, G):
      # KV grows each step: store (K (B,KV_H,S,HD), V (B,KV_H,S,HD))
      cache["kv"][i] = (None, None)
    else:
      cache["gdn"][i] = {
          "recurrent": jnp.zeros((B, G["H_V"], G["DK"], G["DV"]), jnp.float32),
          "conv": jnp.zeros((B, G["CONV_DIM"], 4), jnp.bfloat16),
      }
  return cache


def QJ_layer_is_full(i, G):
  # qwen38_model.layer_is_full (imported lazily to avoid a cycle)
  import qwen38_model as MODEL
  return MODEL.layer_is_full(i, G)


def _gdn_decode_step(hs, Wl, Gs, cache_i):
  """One GDN layer, 1 token, carrying cache. Returns (out_hs, new_cache_i)."""
  # jax_gdn_decode expects (B,1,HID) and returns (layer_out, state, new_conv, core_out)
  G1 = dict(Gs)
  G1["S"] = 1
  # build a G1 geometry for S=1
  G1m = QJ.make_G(B=G1["B"], S=1, HID=G1["HID"], H_K=G1["H_K"], H_V=G1["H_V"],
                  DK=G1["DK"], DV=G1["DV"], Q_H=G1["Q_H"], KV_H=G1["KV_H"], HD=G1["HD"],
                  RD=G1["RD"], CHUNK=G1["CHUNK"])
  out, state, new_conv, _core = QJ.jax_gdn_decode(
      hs, Wl, G1m, cache_i["recurrent"], cache_i["conv"])
  return out, {"recurrent": state, "conv": new_conv}


def _full_decode_step(hs, Wl, Gs, kv, pos):
  """One full-attn layer, 1 token, vs full KV cache. Returns (out_hs, new_kv)."""
  B, HID, Q_H, KV_H, HD, RD = Gs["B"], Gs["HID"], Gs["Q_H"], Gs["KV_H"], Gs["HD"], Gs["RD"]
  residual = hs
  hs = QJ._rms1w(hs, Wl["input_layernorm.weight"])
  qg = (hs @ Wl["self_attn.q_proj.weight"].T).reshape(B, 1, Q_H, HD * 2)
  qt, gate = jnp.split(qg, 2, axis=-1)
  kk_new = (hs @ Wl["self_attn.k_proj.weight"].T).reshape(B, 1, KV_H, HD)
  vv_new = (hs @ Wl["self_attn.v_proj.weight"].T).reshape(B, 1, KV_H, HD)
  qt = QJ._rms1w(qt, Wl["self_attn.q_norm.weight"])
  kk_new = QJ._rms1w(kk_new, Wl["self_attn.k_norm.weight"])
  # RoPE at the new position (head-first (B,H,1,HD))
  qt = QJ._partial_rope(qt.transpose(0, 2, 1, 3), pos, Gs).transpose(0, 2, 1, 3)
  kk_new = QJ._partial_rope(kk_new.transpose(0, 2, 1, 3), pos, Gs).transpose(0, 2, 1, 3)
  # append to KV. Cache layout (B, KV_H, S, HD) head-first (matches HF DynamicCache).
  kk_h = kk_new.transpose(0, 2, 1, 3)   # (B, KV_H, 1, HD)
  vv_h = vv_new.transpose(0, 2, 1, 3)   # (B, KV_H, 1, HD)
  # A third tuple item opts into a fixed-capacity cache. Its scalar length
  # changes as data, so consecutive decode steps can reuse one executable.
  # The caller must provision enough capacity for the requested generation.
  static_cache = len(kv) == 3
  if static_cache:
    K, V, valid_length = kv
    K = jax.lax.dynamic_update_slice(K, kk_h, (0, 0, valid_length, 0))
    V = jax.lax.dynamic_update_slice(V, vv_h, (0, 0, valid_length, 0))
    valid_length = valid_length + jnp.int32(1)
  else:
    K, V = kv
    K = kk_h if K is None else jnp.concatenate([K, kk_h], axis=2)
    V = vv_h if V is None else jnp.concatenate([V, vv_h], axis=2)
  S_kv = K.shape[2]
  # attention: 1 query vs S_kv keys (GQA: repeat KV to Q heads), causal = all keys valid
  # qt is (B,1,Q_H,HD) seq-first -> head-first (B,Q_H,1,HD); KV is head-first (B,Q_H,S_kv,HD)
  scale = jnp.float32(HD) ** -0.5
  qt_h = qt.transpose(0, 2, 1, 3)                                      # (B,Q_H,1,HD)
  kkv = jnp.repeat(K.astype(jnp.float32), Q_H // KV_H, axis=1)         # (B,Q_H,S_kv,HD)
  vvp = jnp.repeat(V, Q_H // KV_H, axis=1)
  logits = jnp.matmul(qt_h.astype(jnp.float32), kkv.swapaxes(-1, -2)) * scale  # (B,Q_H,1,S_kv)
  if static_cache:
    valid = jnp.arange(S_kv) < valid_length
    logits = jnp.where(valid[None, None, None, :], logits, jnp.finfo(logits.dtype).min)
  aw = jax.nn.softmax(logits.astype(jnp.float32), axis=-1).astype(hs.dtype)
  ov = jnp.matmul(aw, vvp)                                            # (B,Q_H,1,HD)
  ov = ov.transpose(0, 2, 1, 3).reshape(B, 1, -1)
  ov = ov * QJ._sigmoid(gate.reshape(B, 1, -1))
  hs = residual + ov @ Wl["self_attn.o_proj.weight"].T
  residual = hs
  hs = QJ._rms1w(hs, Wl["post_attention_layernorm.weight"])
  hs = residual + QJ._mlp(hs, Wl, Gs)
  return hs, ((K, V, valid_length) if static_cache else (K, V))


def decode_step(params, token, pos, cache, G, *, compute_dtype=None):
  """Advance one token, optionally with FP32 activations and highest matmuls."""
  from contextlib import nullcontext
  if compute_dtype is not None and jnp.dtype(compute_dtype) not in (jnp.dtype(jnp.float32),jnp.dtype(jnp.bfloat16)):
    raise ValueError('compute_dtype must be float32, bfloat16 or None')
  context=jax.default_matmul_precision('highest') if compute_dtype is not None and jnp.dtype(compute_dtype)==jnp.dtype(jnp.float32) else nullcontext()
  with context:
    return _decode_step(params,token,pos,cache,G,compute_dtype)


def _decode_step(params, token, pos, cache, G, compute_dtype):
  """Advance 1 token. token: (B,1) int (jnp or torch); pos: scalar or (B,1) position id.
  Returns (logits (B,1,V), new_cache)."""
  B = G["B"]
  Gs = QJ.make_G(B=B, S=1, HID=G["HID"], H_K=G["H_K"], H_V=G["H_V"], DK=G["DK"], DV=G["DV"],
                 Q_H=G["Q_H"], KV_H=G["KV_H"], HD=G["HD"], RD=G["RD"], CHUNK=G["CHUNK"])
  import torch
  if isinstance(token, torch.Tensor):
    token = jnp.asarray(token.numpy())
  posj = jnp.atleast_1d(jnp.asarray(pos) if not isinstance(pos, int) else jnp.array(pos))
  hs = params["embed"][token.astype(jnp.int32)]    # (B,1,HID)
  if compute_dtype is not None:
    hs = hs.astype(compute_dtype)
  new_cache = {"gdn": {}, "kv": {}}
  for i in range(G["N_LAYERS"]):
    Wl = params["layers"][i]
    if QJ_layer_is_full(i, G):
      hs, kv = _full_decode_step(hs, Wl, Gs, cache["kv"][i], posj)
      new_cache["kv"][i] = kv
    else:
      hs, ci = _gdn_decode_step(hs, Wl, Gs, cache["gdn"][i])
      new_cache["gdn"][i] = ci
  hs = QJ._rms1w(hs, params["final_norm"])
  logits = hs @ params["lm_head"]                    # (B,1,V)
  return logits, new_cache


def greedy_generate(params, input_ids, G, max_new_tokens):
  """Full generation: prefill input_ids then greedy-decode max_new_tokens.
  Returns (generated_token_ids (B, max_new_tokens),). Deterministic (argmax, no sampling)."""
  B, S0 = input_ids.shape
  # prefill: run the full prefill over input_ids to get the cache + last logits
  from qwen38_model import prefill_hidden
  Gs = QJ.make_G(B=B, S=S0, HID=G["HID"], H_K=G["H_K"], H_V=G["H_V"], DK=G["DK"], DV=G["DV"],
                 Q_H=G["Q_H"], KV_H=G["KV_H"], HD=G["HD"], RD=G["RD"], CHUNK=G["CHUNK"])
  # build the cache from a prefill by replaying layers capturing states. For now the
  # reference driver (E7) compares against HF's DynamicCache; this standalone path is the
  # JAX candidate. (Prefill cache construction = run prefill_hidden per-layer with capture;
  # see the E7 driver which reuses the same layer fns with capture hooks.)
  raise NotImplementedError(
      "prefill cache construction is wired in the E7 driver (needs per-layer state capture "
      "during prefill); decode_step is validated here. See run_e7_generation.py.")
