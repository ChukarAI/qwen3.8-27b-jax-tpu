"""Reusable text generation using the project's existing Qwen JAX layers.

This is the correctness path, not a serving engine. Generation allocates KV
capacity once so a compiled decode step can be reused as its valid length grows.
Keep the geometry dict closed over (or otherwise static) when using jax.jit.
No tokenizer or remote model download is required by this module.
"""
import jax
import jax.numpy as jnp
from contextlib import nullcontext

import qwen35_jax as QJ
import qwen38_model as MODEL
import qwen38_decode as DECODE


def prefill_layer_with_cache(hs, weights, G, layer_index, cache_capacity=None):
    """Run one canonical layer and capture its cache from the same input.

    Shared by full-model generation and layer diagnostics; all layer arithmetic
    still lives in qwen35_jax. The only extra work captures raw history/K/V.
    """
    B, S, _ = hs.shape
    gs = QJ.make_G(B=B, S=S, HID=G["HID"], H_K=G["H_K"], H_V=G["H_V"],
                   DK=G["DK"], DV=G["DV"], Q_H=G["Q_H"], KV_H=G["KV_H"],
                   HD=G["HD"], RD=G["RD"], CHUNK=G["CHUNK"])
    normed = QJ._rms1w(hs, weights["input_layernorm.weight"])
    if MODEL.layer_is_full(layer_index, G):
        pos = jnp.arange(S)
        keys = (normed @ weights["self_attn.k_proj.weight"].T).reshape(B, S, G["KV_H"], G["HD"])
        keys = QJ._rms1w(keys, weights["self_attn.k_norm.weight"])
        keys = QJ._partial_rope(keys.transpose(0, 2, 1, 3), pos, gs)
        values = (normed @ weights["self_attn.v_proj.weight"].T).reshape(
            B, S, G["KV_H"], G["HD"]).transpose(0, 2, 1, 3)
        if cache_capacity is None:
            entry = (keys, values)
        else:
            padding = ((0, 0), (0, 0), (0, cache_capacity-S), (0, 0))
            entry = (jnp.pad(keys, padding), jnp.pad(values, padding), jnp.asarray(S, jnp.int32))
        return QJ.jax_full_layer(hs, weights, gs, pos)[0], entry
    raw = normed @ weights["linear_attn.in_proj_qkv.weight"].T
    width = weights["linear_attn.conv1d.weight"].shape[-1]
    history = raw.transpose(0, 2, 1)[:, :, -width:]
    if S < width:
        history = jnp.pad(history, ((0, 0), (0, 0), (width-S, 0)))
    out, state, _, _ = QJ.jax_gdn_layer(hs, weights, gs)
    return out, {"recurrent": state, "conv": history}


def prefill_with_cache(params, input_ids, G, cache_capacity=None, *, compute_dtype=None):
    """Prefill with optional FP32 activations; checkpoint storage is unchanged.

    FP32 mode requests highest matmul precision, including on TPU. None retains
    the original activation dtype and caller precision policy.
    """
    if compute_dtype is not None and jnp.dtype(compute_dtype) not in (jnp.dtype(jnp.float32),jnp.dtype(jnp.bfloat16)):
        raise ValueError('compute_dtype must be float32, bfloat16 or None')
    context=jax.default_matmul_precision('highest') if compute_dtype is not None and jnp.dtype(compute_dtype)==jnp.dtype(jnp.float32) else nullcontext()
    with context:
        return _prefill_with_cache(params,input_ids,G,cache_capacity,compute_dtype)


def _prefill_with_cache(params, input_ids, G, cache_capacity, compute_dtype):
    """Return last-position logits (B,1,V) and a JAX-owned decode cache.

    Existing layer functions remain the sole source of layer math. Additional
    projections capture raw convolution history and normalized/rotated keys;
    no attention, recurrent update, residual or MLP is reimplemented here.
    All work is JAX-traceable. Prompts shorter than the conv width are left
    padded with zeros, matching the zero history of a causal convolution.
    """
    ids = jnp.asarray(input_ids, dtype=jnp.int32)
    if ids.ndim != 2 or ids.shape[1] == 0:
        raise ValueError("input_ids must have shape (batch, positive sequence length)")
    B, S = ids.shape
    if B != G["B"]:
        raise ValueError("input batch size differs from model geometry")
    if cache_capacity is not None and (not isinstance(cache_capacity, int) or cache_capacity < S):
        raise ValueError("cache_capacity must be an integer at least as large as the prompt")
    hs = params["embed"][ids]
    if compute_dtype is not None:
        hs = hs.astype(compute_dtype)
    cache = {"gdn": {}, "kv": {}}
    for i in range(G["N_LAYERS"]):
        hs, entry = prefill_layer_with_cache(hs, params["layers"][i], G, i,
                                             cache_capacity=cache_capacity)
        cache["kv" if MODEL.layer_is_full(i, G) else "gdn"][i] = entry
    last_hidden = QJ._rms1w(hs[:, -1:, :], params["final_norm"])
    return last_hidden @ params["lm_head"], cache


def prepare_decode_inputs(token, pos, cache, sharding):
    """Place every carried input on the decode mesh before the first call.

    Shape stability alone is insufficient: an uncommitted single-device token
    or length becomes mesh-committed after a sharded decode, changing JIT's
    input type on the next call. Preserve all values, dtypes and cache shapes.
    Parameter shardings are deliberately left to the caller.
    """
    return jax.device_put((token, pos, cache), sharding)


def greedy_generate(params, input_ids, G, max_new_tokens, *, decode_sharding=None, compute_dtype=None):
    """Return generated token IDs (B,N), using this implementation's own cache.

    Every next input is the JAX model's previous argmax: this is free-running
    generation, rather than a teacher-forced reference-token comparison.
    Pass the replicated decode mesh as decode_sharding for multi-device use;
    this keeps token/cache placement stable while preserving weight sharding.
    """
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
        p, x, G, cache_capacity=ids.shape[1]+max_new_tokens,compute_dtype=compute_dtype)
    if decode_sharding is not None:
        prefill = jax.jit(prefill, out_shardings=decode_sharding)
    logits, cache = prefill(params, ids)
    token = jnp.argmax(logits[:, -1, :], axis=-1).astype(jnp.int32)[:, None]
    generated = [token]
    compute_options = {} if compute_dtype is None else {"compute_dtype":compute_dtype}
    step_fn = jax.jit(lambda p, t, pos, c: DECODE.decode_step(p, t, pos, c, G,**compute_options),
                      **({"out_shardings": decode_sharding} if decode_sharding is not None else {}))
    for step in range(1, max_new_tokens):
        pos = jnp.asarray(ids.shape[1]+step-1, dtype=jnp.int32)
        if decode_sharding is not None:
            token, pos, cache = prepare_decode_inputs(token, pos, cache, decode_sharding)
        logits, cache = step_fn(params, token, pos, cache)
        token = jnp.argmax(logits[:, -1, :], axis=-1).astype(jnp.int32)[:, None]
        generated.append(token)
    return jnp.concatenate(generated, axis=1)
