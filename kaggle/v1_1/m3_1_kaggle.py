"""Config-driven params builder + lightweight TP sharding plan (v1.1).

Re-packs the flat {tensor_name: jax.Array} dict from m3_1_loader.stream_load
into the nested params pytree consumed by qwen38_model:

  {'embed': (V,HID), 'final_norm': (HID,), 'lm_head': (HID,V) or tied,
   'layers': {i: {attr: tensor}}}

The loader keeps Linear weights in HF (out, in) layout (consumers do W.T) and
transposes lm_head only. If the checkpoint has no ``lm_head.weight`` and the
config sets ``tie_word_embeddings=True``, lm_head is bound to the transposed
embedding; otherwise a missing lm_head is a fail-closed error.
"""
import collections

import jax
import jax.numpy as jnp

from qwen_config import QwenTextConfig

LAYER_PREFIX = "model.language_model.layers."
EMBED_NAME = "model.language_model.embed_tokens.weight"
FINAL_NORM_NAME = "model.language_model.norm.weight"
LM_HEAD_NAME = "lm_head.weight"

G_NT = collections.namedtuple('G', [
    'B', 'S', 'HID', 'H_K', 'H_V', 'DK', 'DV',
    'KEY_DIM', 'VAL_DIM', 'CONV_DIM', 'REPEAT',
    'Q_H', 'KV_H', 'HD', 'RD', 'Q_OUT', 'Q_HEAD', 'KV_HEAD', 'CHUNK',
    'VOCAB', 'N_LAYERS', 'I', 'FULL_INTERVAL', 'CONV_K', 'EPS', 'THETA',
])


def get_G(cfg: QwenTextConfig, S: int = 1, B: int = 1, CHUNK: int = 64) -> G_NT:
    """Hashable geometry NamedTuple derived from QwenTextConfig."""
    return G_NT(
        B=B, S=S, HID=cfg.hidden_size,
        H_K=cfg.linear_num_key_heads, H_V=cfg.linear_num_value_heads,
        DK=cfg.linear_key_head_dim, DV=cfg.linear_value_head_dim,
        KEY_DIM=cfg.linear_num_key_heads * cfg.linear_key_head_dim,
        VAL_DIM=cfg.linear_num_value_heads * cfg.linear_value_head_dim,
        CONV_DIM=(2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim
                  + cfg.linear_num_value_heads * cfg.linear_value_head_dim),
        REPEAT=cfg.linear_num_value_heads // cfg.linear_num_key_heads,
        Q_H=cfg.num_attention_heads, KV_H=cfg.num_key_value_heads,
        HD=cfg.head_dim, RD=cfg.rotary_dim,
        Q_OUT=cfg.num_attention_heads * cfg.head_dim * 2,
        Q_HEAD=cfg.head_dim, KV_HEAD=cfg.head_dim, CHUNK=CHUNK,
        VOCAB=cfg.vocab_size, N_LAYERS=cfg.num_hidden_layers,
        I=cfg.intermediate_size,
        FULL_INTERVAL=cfg.full_attention_interval,
        CONV_K=cfg.linear_conv_kernel_dim,
        EPS=cfg.rms_norm_eps, THETA=cfg.rope_theta,
    )


def pack_params(flat: dict, cfg: QwenTextConfig, verbose: bool = True):
    """Flat HF-layout tensors -> nested params pytree for qwen38_model."""
    n_layers = cfg.num_hidden_layers
    params = {"layers": {i: {} for i in range(n_layers)}}
    for name, jax_arr in flat.items():
        if not name.startswith(LAYER_PREFIX):
            continue
        rest = name[len(LAYER_PREFIX):]
        li_str, _, attr = rest.partition(".")
        li = int(li_str)
        if li >= n_layers:
            raise RuntimeError(f"layer index {li} >= num_hidden_layers {n_layers}")
        params["layers"][li][attr] = jax_arr
    missing_layers = [i for i in range(n_layers) if not params["layers"][i]]
    if missing_layers:
        raise RuntimeError(f"no tensors found for layers {missing_layers}")
    for top in (EMBED_NAME, FINAL_NORM_NAME):
        if top not in flat:
            raise RuntimeError(f"missing top-level tensor {top}")
    params["embed"] = flat[EMBED_NAME]
    params["final_norm"] = flat[FINAL_NORM_NAME]
    if LM_HEAD_NAME in flat:
        params["lm_head"] = flat[LM_HEAD_NAME]
    elif cfg.tie_word_embeddings:
        params["lm_head"] = jnp.transpose(flat[EMBED_NAME], (1, 0))
    else:
        raise RuntimeError(
            f"missing {LM_HEAD_NAME} and tie_word_embeddings=False")
    if verbose:
        n_per_layer = sum(len(v) for v in params["layers"].values())
        print(f"[pack] {n_per_layer} layer-tensor leaves across {n_layers} "
              f"layers; embed {params['embed'].shape} "
              f"lm_head {params['lm_head'].shape} "
              f"tied={LM_HEAD_NAME not in flat}", flush=True)
    return params
