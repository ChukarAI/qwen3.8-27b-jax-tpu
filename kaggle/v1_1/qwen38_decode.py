"""Config-driven autoregressive decode step (v1.1).

Carries per-layer state after a prefill:
  * linear-attention layers: recurrent state (B, H_V, DK, DV) fp32 and raw conv
    history (B, CONV_DIM, CONV_K). Conv history follows ``act_dtype``.
  * full-attention layers: KV (B, KV_H, S, HD) grown each step (or a fixed
    capacity buffer with a scalar valid length). KV dtype follows the
    activation dtype.

FP32 mode reproduces v1.0 numerics exactly; BF16 mode keeps the numerically
sensitive math (RMSNorm, RoPE, softmax, GDN core) in FP32 and rounds state
and activations to bf16.
"""
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding

import qwen35_jax as QJ
import qwen38_model as MODEL


def _state_dtype(act_dtype):
    return jnp.float32 if act_dtype == "fp32" else jnp.bfloat16


def make_cache(G, act_dtype="fp32"):
    """Empty cache after a prefill (states filled by the prefill path)."""
    dt = _state_dtype(act_dtype)
    B = G["B"]
    cache = {"gdn": {}, "kv": {}}
    for i in range(G["N_LAYERS"]):
        if MODEL.layer_is_full(i, G):
            cache["kv"][i] = (None, None)
        else:
            cache["gdn"][i] = {
                "recurrent": jnp.zeros((B, G["H_V"], G["DK"], G["DV"]), jnp.float32),
                "conv": jnp.zeros((B, G["CONV_DIM"], G["CONV_K"]), dt),
            }
    return cache


def _gdn_decode_step(hs, Wl, G, cache_i):
    G1 = dict(G)
    G1["S"] = 1
    out, state, new_conv, _ = QJ.jax_gdn_decode(
        hs, Wl, G1, cache_i["recurrent"], cache_i["conv"])
    return out, {"recurrent": state.astype(cache_i["recurrent"].dtype),
                 "conv": new_conv}


def _match_cache_sharding(x, like):
    sharding = jax.typeof(like).sharding
    if isinstance(sharding, NamedSharding) and len(sharding.mesh.shape) > 0:
        return jax.lax.with_sharding_constraint(x, sharding)
    return x


def _full_decode_step(hs, Wl, Gs, kv, pos):
    B, HID, Q_H, KV_H, HD = Gs["B"], Gs["HID"], Gs["Q_H"], Gs["KV_H"], Gs["HD"]
    residual = hs
    hs = QJ._rms1w(hs, Wl["input_layernorm.weight"], Gs["EPS"])
    qg = (hs @ Wl["self_attn.q_proj.weight"].T).reshape(B, 1, Q_H, HD * 2)
    qt, gate = jnp.split(qg, 2, axis=-1)
    kk_new = (hs @ Wl["self_attn.k_proj.weight"].T).reshape(B, 1, KV_H, HD)
    vv_new = (hs @ Wl["self_attn.v_proj.weight"].T).reshape(B, 1, KV_H, HD)
    qt = QJ._rms1w(qt, Wl["self_attn.q_norm.weight"], Gs["EPS"])
    kk_new = QJ._rms1w(kk_new, Wl["self_attn.k_norm.weight"], Gs["EPS"])
    qt = QJ._partial_rope(qt.transpose(0, 2, 1, 3), pos, Gs).transpose(0, 2, 1, 3)
    kk_new = QJ._partial_rope(kk_new.transpose(0, 2, 1, 3), pos, Gs).transpose(0, 2, 1, 3)
    kk_h = kk_new.transpose(0, 2, 1, 3)
    vv_h = vv_new.transpose(0, 2, 1, 3)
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
    scale = jnp.float32(HD) ** -0.5
    qt_h = qt.transpose(0, 2, 1, 3)
    kkv = _match_cache_sharding(
        QJ._repeat_interleave(K.astype(jnp.float32), Q_H // KV_H, axis=1), K)
    vvp = _match_cache_sharding(
        QJ._repeat_interleave(V, Q_H // KV_H, axis=1), V)
    logits = jnp.matmul(qt_h.astype(jnp.float32), kkv.swapaxes(-1, -2)) * scale
    if static_cache:
        valid = jnp.arange(S_kv) < valid_length
        logits = jnp.where(valid[None, None, None, :], logits,
                           jnp.finfo(logits.dtype).min)
    aw = jax.nn.softmax(logits.astype(jnp.float32), axis=-1).astype(hs.dtype)
    ov = jnp.matmul(aw, vvp)
    ov = ov.transpose(0, 2, 1, 3).reshape(B, 1, -1)
    ov = ov * QJ._sigmoid(gate.reshape(B, 1, -1))
    hs = residual + ov @ Wl["self_attn.o_proj.weight"].T
    residual = hs
    hs = QJ._rms1w(hs, Wl["post_attention_layernorm.weight"], Gs["EPS"])
    hs = residual + QJ._mlp(hs, Wl, Gs)
    return hs, ((K, V, valid_length) if static_cache else (K, V))


def decode_step(params, token, pos, cache, G, act_dtype="fp32"):
    """Advance one token. FP32 mode uses highest matmul precision (v1.0 path)."""
    from contextlib import nullcontext
    adt = MODEL.act_dtype_of(act_dtype)
    if adt == jnp.float32:
        context = jax.default_matmul_precision("highest")
    else:
        context = nullcontext()
    with context:
        return _decode_step(params, token, pos, cache, G, adt)


def _decode_step(params, token, pos, cache, G, adt):
    B = G["B"]
    Gs = dict(G)
    Gs["S"] = 1
    import torch
    if isinstance(token, torch.Tensor):
        token = jnp.asarray(token.numpy())
    posj = jnp.atleast_1d(jnp.asarray(pos) if not isinstance(pos, int)
                          else jnp.array(pos))
    hs = params["embed"][token.astype(jnp.int32)].astype(adt)
    new_cache = {"gdn": {}, "kv": {}}
    for i in range(G["N_LAYERS"]):
        Wl = params["layers"][i]
        if MODEL.layer_is_full(i, G):
            hs, kv = _full_decode_step(hs, Wl, Gs, cache["kv"][i], posj)
            new_cache["kv"][i] = kv
        else:
            hs, ci = _gdn_decode_step(hs, Wl, Gs, cache["gdn"][i])
            new_cache["gdn"][i] = ci
    hs = QJ._rms1w(hs, params["final_norm"], G["EPS"])
    logits = hs @ params["lm_head"]
    return logits, new_cache


def greedy_generate(params, input_ids, G, max_new_tokens, act_dtype="fp32"):
    """Free-running greedy generation using this module's cache."""
    if not isinstance(max_new_tokens, int) or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a nonnegative integer")
    ids = jnp.asarray(input_ids, dtype=jnp.int32)
    if ids.ndim != 2 or ids.shape[1] == 0:
        raise ValueError("input_ids must have shape (batch, positive sequence length)")
    if ids.shape[0] != G["B"]:
        raise ValueError("input batch size differs from model geometry")
    if max_new_tokens == 0:
        return jnp.empty((ids.shape[0], 0), dtype=jnp.int32)
    import qwen38_generation as GEN
    logits, cache = GEN.prefill_with_cache(
        params, ids, G, cache_capacity=ids.shape[1] + max_new_tokens,
        act_dtype=act_dtype)
    token = jnp.argmax(logits[:, -1, :], axis=-1).astype(jnp.int32)[:, None]
    generated = [token]
    for step in range(1, max_new_tokens):
        pos = jnp.asarray(ids.shape[1] + step - 1, dtype=jnp.int32)
        logits, cache = decode_step(params, token, pos, cache, G, act_dtype)
        token = jnp.argmax(logits[:, -1, :], axis=-1).astype(jnp.int32)[:, None]
        generated.append(token)
    return jnp.concatenate(generated, axis=1)
