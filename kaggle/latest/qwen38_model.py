"""Standalone JAX Qwen3.8 (qwen3_5) TEXT model — our own implementation.

Composes the validated layer functions from qwen35_jax.py into the full
embedding -> 64 decoder layers (48 GDN + 16 full-attn, full at i%4==3) -> final norm
-> lm_head -> logits, with a deterministic prefill forward. Geometry-parameterized so
it runs at the real 27B geometry (on TPU, sharded — see E5) and at small geometry
(offline parity). This is the project's own reproducible implementation (independent
of sglang-jax), and the correctness foundation / fallback.

Params layout (all bf16 unless noted), matching the HF safetensors layout for the text
path (see convert_checkpoint.py for the real-weight loader):
  {
    'embed':        (V, HID)      # token embedding
    'final_norm':   (HID,)        # (1+w) RMSNorm weight (zero-init convention)
    'lm_head':      (HID, V)      # logits = hs @ lm_head   (HF stores (V,HID); we store T)
    'layers': {
       i: {  # per-layer, HF layout (out,in) — layer funcs transpose
         'input_layernorm.weight': (HID,),
         'post_attention_layernorm.weight': (HID,),
         # GDN layer (i%4 != 3):
         'linear_attn.in_proj_qkv.weight': (2*H_K*D_K + H_V*D_V, HID),
         'linear_attn.in_proj_z.weight':   (H_V*D_V, HID),
         'linear_attn.in_proj_b.weight':   (H_V, HID),
         'linear_attn.in_proj_a.weight':   (H_V, HID),
         'linear_attn.conv1d.weight':      (conv_dim, 1, 4),
         'linear_attn.dt_bias':            (H_V,),
         'linear_attn.A_log':              (H_V,),
         'linear_attn.norm.weight':        (D_V,),
         'linear_attn.out_proj.weight':    (HID, H_V*D_V),
         # full-attn layer (i%4 == 3):
         'self_attn.q_proj.weight': (Q_H*HD*2, HID),  # q + gate
         'self_attn.k_proj.weight': (KV_H*HD, HID),
         'self_attn.v_proj.weight': (KV_H*HD, HID),
         'self_attn.o_proj.weight': (HID, Q_H*HD),
         'self_attn.q_norm.weight': (HD,),
         'self_attn.k_norm.weight': (HD,),
         # both:
         'mlp.gate_proj.weight': (I, HID),
         'mlp.up_proj.weight':   (I, HID),
         'mlp.down_proj.weight': (HID, I),
       },
       ...
    }
  }

NOTE: prefill-only for now (returns logits + greedy token ids). The decode step (1
token, carrying GDN recurrent/conv states + full-attn KV cache) is added in the TPU
(E5) phase where it's needed.
"""
import jax
import jax.numpy as jnp
import qwen35_jax as QJ


def make_model_cfg(HID, H_K, H_V, D_K, D_V, Q_H, KV_H, HD, RD, VOCAB, N_LAYERS,
                   I, CHUNK=64, full_interval=4):
  """Top-level model geometry (S is set per-call from the input)."""
  base = QJ.make_G(B=1, S=1, HID=HID, H_K=H_K, H_V=H_V, DK=D_K, DV=D_V,
                   Q_H=Q_H, KV_H=KV_H, HD=HD, RD=RD, CHUNK=CHUNK)
  base["VOCAB"] = VOCAB
  base["N_LAYERS"] = N_LAYERS
  base["I"] = I
  base["FULL_INTERVAL"] = full_interval
  return base


def layer_is_full(i, G):
  """Full-attention at every FULL_INTERVAL-th layer, 0-indexed i%interval==interval-1
  (matches HF: full at i=3,7,... for interval 4)."""
  return (i + 1) % G["FULL_INTERVAL"] == 0


def _call_layer(hs, Wl, Gs, G, i):
  """Dispatch one decoder layer. Returns (new_hs, extra) where extra is (state,core,conv)
  for GDN or (attn,qpr,kpr) for full — kept for future state/caching."""
  if layer_is_full(i, G):
    pos = jnp.arange(Gs["S"])
    return QJ.jax_full_layer(hs, Wl, Gs, pos)
  return QJ.jax_gdn_layer(hs, Wl, Gs)


def prefill_hidden(params, input_ids, G):
  """Embedding -> all decoder layers -> final RMSNorm. Returns (B,S,HID) normalized hidden
  state (the Qwen3_5TextModel.last_hidden_state). Uses the validated qwen35_jax layers.

  IMPORTANT: G is a Python dict — but jax.jit traces ALL arguments including dicts.
  To use G's ints as Python constants, we either (a) accept G as a `static` arg,
  or (b) unroll the loop outside jit. We chose (a) — make the function jit-friendly
  by having the caller pass G as a static argument via `static_argnames=("G",)`.
  Inside the function we just read from G normally.
  """
  B, S = input_ids.shape
  Gs = QJ.make_G(B=B, S=S, HID=G["HID"], H_K=G["H_K"], H_V=G["H_V"], DK=G["DK"], DV=G["DV"],
                 Q_H=G["Q_H"], KV_H=G["KV_H"], HD=G["HD"], RD=G["RD"], CHUNK=G["CHUNK"])
  hs = params["embed"][input_ids]                       # (B,S,HID)
  for i in range(G["N_LAYERS"]):
    hs = _call_layer(hs, params["layers"][i], Gs, G, i)[0]
  return QJ._rms1w(hs, params["final_norm"])            # (1+w) final RMSNorm


def prefill_logits(params, input_ids, G):
  """Full prefill forward. input_ids: (B,S) int. Returns logits (B,S,V)."""
  hs = prefill_hidden(params, input_ids, G)
  return hs @ params["lm_head"]                          # (B,S,V)


def greedy_tokens(logits):
  """Greedy argmax over the last position (or all positions). Returns (B,S) token ids."""
  return jnp.argmax(logits, axis=-1)


def prefill(params, input_ids, G):
  """Convenience: returns (logits, greedy_token_ids)."""
  logits = prefill_logits(params, input_ids, G)
  return logits, greedy_tokens(logits)
