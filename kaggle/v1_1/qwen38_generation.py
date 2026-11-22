"""Config-driven cache-capturing prefill + greedy generation (v1.1).

The layer arithmetic stays in qwen35_jax; this module only captures raw
convolution history and normalized/rotated K/V for the decode cache.
``act_dtype`` controls activation and cache dtypes (FP32 diagnostic default,
BF16 production); the FP32 path reproduces v1.0 numerics.
"""
import jax
import jax.numpy as jnp
from contextlib import nullcontext

import qwen35_jax as QJ
import qwen38_model as MODEL
import qwen38_decode as DECODE


def prefill_layer_with_cache(hs, weights, G, layer_index, cache_capacity=None,
                             act_dtype="fp32"):
    B, S, _ = hs.shape
    gs = dict(G)
    gs["B"], gs["S"] = B, S
    normed = QJ._rms1w(hs, weights["input_layernorm.weight"], G["EPS"])
    if MODEL.layer_is_full(layer_index, G):
        pos = jnp.arange(S)
        keys = (normed @ weights["self_attn.k_proj.weight"].T).reshape(
            B, S, G["KV_H"], G["HD"])
        keys = QJ._rms1w(keys, weights["self_attn.k_norm.weight"], G["EPS"])
        keys = QJ._partial_rope(keys.transpose(0, 2, 1, 3), pos, gs)
        values = (normed @ weights["self_attn.v_proj.weight"].T).reshape(
            B, S, G["KV_H"], G["HD"]).transpose(0, 2, 1, 3)
        if cache_capacity is None:
            entry = (keys, values)
        else:
            padding = ((0, 0), (0, 0), (0, cache_capacity - S), (0, 0))
            entry = (jnp.pad(keys, padding), jnp.pad(values, padding),
                     jnp.asarray(S, jnp.int32))
        return QJ.jax_full_layer(hs, weights, gs, pos)[0], entry
    raw = normed @ weights["linear_attn.in_proj_qkv.weight"].T
    width = weights["linear_attn.conv1d.weight"].shape[-1]
    history = raw.transpose(0, 2, 1)[:, :, -width:]
    if S < width:
        history = jnp.pad(history, ((0, 0), (0, 0), (width - S, 0)))
    out, state, _, _ = QJ.jax_gdn_layer(hs, weights, gs)
    return out, {"recurrent": state.astype(history.dtype), "conv": history}


def prefill_with_cache(params, input_ids, G, cache_capacity=None,
                       act_dtype="fp32"):
    """Return last-position logits (B,1,V) and a decode cache."""
    adt = MODEL.act_dtype_of(act_dtype)
    if adt == jnp.float32:
        context = jax.default_matmul_precision("highest")
    else:
        context = nullcontext()
    with context:
        return _prefill_with_cache(params, input_ids, G, cache_capacity, adt)


def _prefill_with_cache(params, input_ids, G, cache_capacity, adt):
    ids = jnp.asarray(input_ids, dtype=jnp.int32)
    if ids.ndim != 2 or ids.shape[1] == 0:
        raise ValueError("input_ids must have shape (batch, positive sequence length)")
    B, S = ids.shape
    if B != G["B"]:
        raise ValueError("input batch size differs from model geometry")
    if cache_capacity is not None and (not isinstance(cache_capacity, int)
                                       or cache_capacity < S):
        raise ValueError("cache_capacity must be an integer at least as large as the prompt")
    hs = params["embed"][ids].astype(adt)
    cache = {"gdn": {}, "kv": {}}
    for i in range(G["N_LAYERS"]):
        hs, entry = prefill_layer_with_cache(
            hs, params["layers"][i], G, i, cache_capacity=cache_capacity)
        cache["kv" if MODEL.layer_is_full(i, G) else "gdn"][i] = entry
    last_hidden = QJ._rms1w(hs[:, -1:, :], params["final_norm"], G["EPS"])
    return last_hidden @ params["lm_head"], cache


def prepare_decode_inputs(token, pos, cache, sharding):
    return jax.device_put((token, pos, cache), sharding)


def greedy_generate(params, input_ids, G, max_new_tokens, *,
                    decode_sharding=None, act_dtype="fp32"):
    """Free-running greedy generation with this implementation's cache."""
    if not isinstance(max_new_tokens, int) or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a nonnegative integer")
    ids = jnp.asarray(input_ids, dtype=jnp.int32)
    if ids.ndim != 2 or ids.shape[1] == 0:
        raise ValueError("input_ids must have shape (batch, positive sequence length)")
    if ids.shape[0] != G["B"]:
        raise ValueError("input batch size differs from model geometry")
    if max_new_tokens == 0:
        return jnp.empty((ids.shape[0], 0), dtype=jnp.int32)
    prefill = lambda p, x: prefill_with_cache(
        p, x, G, cache_capacity=ids.shape[1] + max_new_tokens,
        act_dtype=act_dtype)
    if decode_sharding is not None:
        prefill = jax.jit(prefill, out_shardings=decode_sharding)
    logits, cache = prefill(params, ids)
    token = jnp.argmax(logits[:, -1, :], axis=-1).astype(jnp.int32)[:, None]
    generated = [token]
    step_fn = jax.jit(
        lambda p, t, pos, c: DECODE.decode_step(p, t, pos, c, G,
                                                act_dtype=act_dtype),
        **({"out_shardings": decode_sharding}
           if decode_sharding is not None else {}))
    for step in range(1, max_new_tokens):
        pos = jnp.asarray(ids.shape[1] + step - 1, dtype=jnp.int32)
        if decode_sharding is not None:
            token, pos, cache = prepare_decode_inputs(
                token, pos, cache, decode_sharding)
        logits, cache = step_fn(params, token, pos, cache)
        token = jnp.argmax(logits[:, -1, :], axis=-1).astype(jnp.int32)[:, None]
        generated.append(token)
    return jnp.concatenate(generated, axis=1)
