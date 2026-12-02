"""Config-driven Qwen3.5/3.8 text model (v1.1).

Composes the dtype-generic layer functions from qwen35_jax.py into
embedding -> N decoder layers -> final RMSNorm -> lm_head. All geometry comes
from ``qwen_config.QwenTextConfig``; no model-specific constants live here.

``act_dtype`` selects the activation dtype:
  * "fp32" (default): diagnostic parity mode. Identical numerics to v1.0's
    compute_dtype=fp32 path (callers also use highest matmul precision).
  * "bf16": production activations; RMSNorm/SiLU/sigmoid/softmax/conv-accum and
    the GDN core stay in FP32 internally (see qwen35_jax), outputs round to bf16.
"""
import jax
import jax.numpy as jnp
from contextlib import nullcontext

import qwen35_jax as QJ
from qwen_config import QwenTextConfig

ACT_DTYPES = {"fp32": jnp.float32, "bf16": jnp.bfloat16}


def act_dtype_of(act_dtype):
    try:
        return ACT_DTYPES[act_dtype]
    except KeyError as e:
        raise ValueError(f"act_dtype must be one of {sorted(ACT_DTYPES)}") from e


def make_G(cfg: QwenTextConfig, B=1, S=1, CHUNK=64):
    """Geometry dict derived entirely from a QwenTextConfig."""
    G = QJ.make_G(
        B=B, S=S, HID=cfg.hidden_size,
        H_K=cfg.linear_num_key_heads, H_V=cfg.linear_num_value_heads,
        DK=cfg.linear_key_head_dim, DV=cfg.linear_value_head_dim,
        Q_H=cfg.num_attention_heads, KV_H=cfg.num_key_value_heads,
        HD=cfg.head_dim, RD=cfg.rotary_dim, CHUNK=CHUNK,
        CONV_K=cfg.linear_conv_kernel_dim,
        EPS=cfg.rms_norm_eps, THETA=cfg.rope_theta)
    G["VOCAB"] = cfg.vocab_size
    G["N_LAYERS"] = cfg.num_hidden_layers
    G["I"] = cfg.intermediate_size
    G["FULL_INTERVAL"] = cfg.full_attention_interval
    return G


def layer_is_full(i, G):
    """Full-attention at (i + 1) % full_attention_interval == 0."""
    return (i + 1) % G["FULL_INTERVAL"] == 0


def prefill_hidden(params, input_ids, G, act_dtype="fp32"):
    """Embedding -> all layers -> final RMSNorm. Returns (B,S,HID) hidden."""
    adt = act_dtype_of(act_dtype)
    context = (jax.default_matmul_precision("highest")
               if adt == jnp.float32 else nullcontext())
    with context:
        B, S = input_ids.shape
        Gs = dict(G)
        Gs["B"], Gs["S"] = B, S
        hs = params["embed"][input_ids].astype(adt)
        for i in range(G["N_LAYERS"]):
            Wl = params["layers"][i]
            if layer_is_full(i, G):
                hs = QJ.jax_full_layer(hs, Wl, Gs, jnp.arange(S))[0]
            else:
                hs = QJ.jax_gdn_layer(hs, Wl, Gs)[0]
        return QJ._rms1w(hs, params["final_norm"], G["EPS"])


def prefill_logits(params, input_ids, G, act_dtype="fp32"):
    hs = prefill_hidden(params, input_ids, G, act_dtype)
    return hs @ params["lm_head"]


def greedy_tokens(logits):
    return jnp.argmax(logits, axis=-1)


def prefill(params, input_ids, G, act_dtype="fp32"):
    logits = prefill_logits(params, input_ids, G, act_dtype)
    return logits, greedy_tokens(logits)
