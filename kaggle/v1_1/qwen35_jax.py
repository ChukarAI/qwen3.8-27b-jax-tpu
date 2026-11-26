"""Shared JAX implementation of Qwen3.5 / Qwen3.8 text layers (geometry-parameterized).

Single source of truth for the GDN kernels and the layer-level JAX ops, used by BOTH:
  * m2_kaggle.py    — real-weights layer parity on Kaggle (27B geometry, G_REAL)
  * m2_num_test.py  — small-dim NUMERICAL parity vs official HF (small geometry)

This avoids maintaining a drifting second copy of the op sequence. All dims come from a
geometry dict `G` (B and S are read from the input tensor), so the same code runs the real
27B and the tiny test model.

GDN kernels are verbatim from kaggle/maxtext_gdn.py (MaxText Apache-2.0, commit 97273dd),
CPU-parity validated and cross-framework validated vs official torch_chunk_gated_delta_rule.

Layer ops mirror transformers 5.16.1 `qwen3_5` EXACTLY (see m2_kaggle.py docstring):
  bf16 GEMMs (fp32 accum), (1+w) RMSNorm in fp32, GDN plain-w/silu norm, causal conv k=4
  bf16+SiLU, in-kernel l2norm(q,k), partial RoPE fp32 cos/sin -> bf16, GQA head-axis repeat,
  fp32 softmax, FP32-opmath SiLU/sigmoid followed by one dtype round, SwiGLU.
"""
import jax
import jax.lax
import jax.numpy as jnp
from jax import lax
from jax.scipy.linalg import solve_triangular

L2NORM_EPS = 1e-6  # fixed by the official GDN l2norm; not a model-config field

# =====================================================================
# GDN kernels (verbatim from maxtext_gdn.py)
# =====================================================================
def l2norm(x, dim=-1, eps=L2NORM_EPS):
  """Replicate the official torch l2norm EXACTLY, bit-for-bit:
        inv_norm = torch.rsqrt((x * x).sum(dim, keepdim=True) + eps); return x * inv_norm
  torch dtype behavior on a bf16 input:
    - (x*x)            : bf16 products (each rounded to bf16)
    - .sum(keepdim)    : bf16 in, FP32 accumulation (torch opmath), bf16 RESULT
    - + eps            : bf16 (python float doesn't promote)
    - rsqrt            : bf16 in, fp32 opmath, bf16 result
    - x * inv_norm     : bf16 * bf16 -> bf16
  So the whole op stays bf16 with fp32 accumulation in the sum/rsqrt. Output bf16.
  (JAX has no bf16 opmath — a plain jnp.sum on bf16 accumulates in bf16 — so we must
  accumulate in fp32 explicitly and round back, exactly as torch does.)"""
  xx = x * x                                                              # bf16 products
  s = jnp.sum(xx.astype(jnp.float32), axis=dim, keepdims=True).astype(x.dtype)  # fp32 accum -> bf16
  s_plus = (s.astype(jnp.float32) + eps).astype(x.dtype)                  # +eps in fp32 -> bf16
  inv = jax.lax.rsqrt(s_plus.astype(jnp.float32)).astype(x.dtype)         # rsqrt fp32 -> bf16
  return x * inv                                                          # bf16 * bf16 -> bf16


def jax_chunk_gated_delta_rule(query, key, value, g, beta, chunk_size=64,
                               initial_state=None, use_qk_norm_in_gdn=False,
                               compute_dtype=jnp.bfloat16):
  initial_dtype = query.dtype
  if use_qk_norm_in_gdn:
    query = l2norm(query, dim=-1, eps=L2NORM_EPS)
    key = l2norm(key, dim=-1, eps=L2NORM_EPS)
  g = g.astype(jnp.float32)
  query = query.astype(compute_dtype)
  key = key.astype(compute_dtype)
  value = value.astype(compute_dtype)
  beta = beta.astype(compute_dtype)
  scale = jax.lax.rsqrt(jnp.array(query.shape[-1], dtype=jnp.float32)).astype(compute_dtype)
  query = query * scale
  B, seq_len, H, K_dim = key.shape
  V_dim = value.shape[-1]
  pad_len = (chunk_size - (seq_len % chunk_size)) % chunk_size
  if pad_len > 0:
    def pad_fn(x, val=0.0):
      return jnp.pad(x, ((0, 0), (0, pad_len)) + ((0, 0),) * (x.ndim - 2), constant_values=val)
    query, key, value = pad_fn(query), pad_fn(key), pad_fn(value)
    g, beta = pad_fn(g), pad_fn(beta)
  num_chunks = query.shape[1] // chunk_size

  def to_chunk(x):
    return x.reshape(B, num_chunks, chunk_size, H, -1).transpose(0, 1, 3, 2, 4)

  def to_chunk_scalar(x):
    return x.reshape(B, num_chunks, chunk_size, H).transpose(0, 1, 3, 2)

  q_c, k_c, v_c = to_chunk(query), to_chunk(key), to_chunk(value)
  g_c, beta_c = to_chunk_scalar(g), to_chunk_scalar(beta)
  g_cumsum = jnp.cumsum(g_c, axis=-1)
  k_beta = k_c * beta_c[..., None]
  S = jnp.matmul(k_beta, k_c.swapaxes(-1, -2), precision=jax.lax.Precision.HIGHEST).astype(jnp.float32)
  g_diff = g_cumsum[..., :, None] - g_cumsum[..., None, :]
  mask = jnp.tril(jnp.ones((chunk_size, chunk_size), dtype=bool), k=-1)
  g_diff = jnp.where(mask, g_diff, -1e30)
  S = S * jnp.exp(g_diff)
  S = jnp.where(mask, S, 0.0)
  identity = jnp.eye(chunk_size, dtype=jnp.float32)
  A = solve_triangular(identity + S, jnp.broadcast_to(identity, S.shape), lower=True, unit_diagonal=True)
  v_beta = v_c * beta_c[..., None]
  u_chunks = jnp.matmul(A, v_beta.astype(jnp.float32), precision=jax.lax.Precision.HIGHEST).astype(compute_dtype)
  k_beta_g = k_beta.astype(jnp.float32) * jnp.exp(g_cumsum)[..., None]
  w_chunks = jnp.matmul(A, k_beta_g, precision=jax.lax.Precision.HIGHEST).astype(compute_dtype)
  pv, ps = (1, 0, 2, 3, 4), (1, 0, 2, 3)
  w_scan, u_scan = w_chunks.transpose(pv), u_chunks.transpose(pv)
  k_scan, q_scan, g_scan = k_c.transpose(pv), q_c.transpose(pv), g_cumsum.transpose(ps)
  h_init = jnp.zeros((B, H, K_dim, V_dim), dtype=jnp.float32) if initial_state is None else initial_state.astype(jnp.float32)
  xs = (w_scan, u_scan, q_scan, k_scan, g_scan)

  def scan_body(h, args):
    w, u, q, k, g = args
    prec = jax.lax.Precision.HIGHEST
    q_g = q.astype(jnp.float32) * jnp.exp(g)[..., None]
    attn_inter = jnp.matmul(q_g, h, precision=prec)
    v_prime = jnp.matmul(w.astype(jnp.float32), h, precision=prec)
    v_new = u.astype(jnp.float32) - v_prime
    attn = jnp.matmul(q, k.swapaxes(-1, -2), precision=prec).astype(jnp.float32)
    g_diff = g[..., :, None] - g[..., None, :]
    mask_intra = jnp.tril(jnp.ones((chunk_size, chunk_size), dtype=bool))
    g_diff = jnp.where(mask_intra, g_diff, -1e30)
    attn_i = jnp.where(mask_intra, attn * jnp.exp(g_diff), 0.0)
    o_c = attn_inter + jnp.matmul(attn_i, v_new, precision=prec)
    h_new = h * jnp.exp(g[..., -1, None, None])
    k_i_g_diff = k.astype(jnp.float32) * jnp.exp(g[..., -1, None] - g)[..., None]
    h_new = h_new + jnp.matmul(k_i_g_diff.swapaxes(-1, -2), v_new, precision=prec)
    return h_new, o_c

  final_h, o_chunks = lax.scan(scan_body, h_init, xs)
  o = o_chunks.transpose(1, 0, 3, 2, 4).reshape(B, -1, H, V_dim)
  if pad_len > 0:
    o = o[:, :seq_len, :, :]
  o = o.astype(initial_dtype)
  return o, (final_h if initial_state is not None else None)


def jax_ar_gated_delta_rule(query, key, value, g, beta, initial_state,
                            use_qk_norm_in_gdn=False, compute_dtype=jnp.bfloat16):
  initial_dtype = query.dtype
  if use_qk_norm_in_gdn:
    query = l2norm(query, dim=-1, eps=L2NORM_EPS)
    key = l2norm(key, dim=-1, eps=L2NORM_EPS)
  query = query.astype(compute_dtype)
  key = key.astype(compute_dtype)
  value = value.astype(compute_dtype)
  beta = beta.astype(compute_dtype)
  g = g.astype(jnp.float32)
  q, k, v = query.squeeze(1), key.squeeze(1), value.squeeze(1)
  g, beta = g.squeeze(1), beta.squeeze(1)
  scale = jax.lax.rsqrt(jnp.array(q.shape[-1], dtype=jnp.float32)).astype(compute_dtype)
  q = q * scale
  g_exp, beta_exp = jnp.exp(g)[..., None], beta[..., None]
  k_beta, v_beta = k * beta_exp, v * beta_exp
  state = initial_state.astype(jnp.float32)
  k_cumdecay = (k_beta.astype(jnp.float32) * g_exp)[..., None, :]
  v_prime = jnp.matmul(k_cumdecay, state, precision=jax.lax.Precision.HIGHEST).squeeze(-2)
  v_new = v_beta.astype(jnp.float32) - v_prime
  q_g = (q.astype(jnp.float32) * g_exp)[..., None, :]
  attn_inter = jnp.matmul(q_g, state, precision=jax.lax.Precision.HIGHEST).squeeze(-2)
  attn_intra = jnp.sum(q.astype(jnp.float32) * k.astype(jnp.float32), axis=-1, keepdims=True)
  core_attn_out = attn_inter + attn_intra * v_new
  new_state = state * g_exp[..., None] + jnp.matmul(
      k.astype(jnp.float32)[..., None], v_new[..., None, :], precision=jax.lax.Precision.HIGHEST)
  return core_attn_out[:, None, :, :].astype(initial_dtype), new_state

# =====================================================================
# Geometry
# =====================================================================
def make_G(B, S, HID, H_K, H_V, DK, DV, Q_H, KV_H, HD, RD, CHUNK,
           CONV_K, EPS, THETA):
  G = {
      "B": B, "S": S, "HID": HID,
      "H_K": H_K, "H_V": H_V, "DK": DK, "DV": DV,
      "KEY_DIM": H_K * DK, "VAL_DIM": H_V * DV,
      "CONV_DIM": 2 * H_K * DK + H_V * DV,
      "REPEAT": H_V // H_K,
      "Q_H": Q_H, "KV_H": KV_H, "HD": HD,
      "Q_OUT": Q_H * HD * 2,      # q_proj out = H_q * (q|gate) = H_q * HD * 2
      "Q_HEAD": HD, "KV_HEAD": HD,
      "RD": RD, "CHUNK": CHUNK,
      "CONV_K": CONV_K, "EPS": EPS, "THETA": THETA,
  }
  # Sanity checks: these run at Python construction time, NOT inside jax.jit.
  # Don't put asserts here that evaluate inside a traced function.
  return G


# =====================================================================
# Layer-level JAX ops (geometry-parameterized)
# =====================================================================
def _rms1w(x, w, eps):
  """Qwen3_5RMSNorm: fp32, (1+w), scale multiply in fp32, cast to x.dtype."""
  xf = x.astype(jnp.float32)
  y = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
  return (y * (1.0 + w.astype(jnp.float32))).astype(x.dtype)


def _gdn_norm(x, w, z, eps):
  """Qwen3_5RMSNormGated: plain w; (normed_fp32 -> x.dtype * w[x.dtype]) * silu(gate f32)."""
  xf = x.astype(jnp.float32)
  normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
  normed_bf = w.astype(x.dtype) * normed.astype(x.dtype)
  return (normed_bf * jax.nn.silu(z.astype(jnp.float32))).astype(x.dtype)


def _sigmoid(x):
  """PyTorch opmath: evaluate in FP32, then round once to the input dtype."""
  return jax.nn.sigmoid(x.astype(jnp.float32)).astype(x.dtype)


def _silu(x):
  """Keep SiLU's internal sigmoid/product in FP32 before the BF16 round."""
  return jax.nn.silu(x.astype(jnp.float32)).astype(x.dtype)


def _mlp(x, W, G):
  g = x @ W["mlp.gate_proj.weight"].T
  u = x @ W["mlp.up_proj.weight"].T
  return (_silu(g) * u) @ W["mlp.down_proj.weight"].T


def _repeat_interleave(x, repeats, axis):
  # jnp.repeat lowers to a rank-5 broadcast that can become indivisible on TP=8.
  if repeats == 1:
    return x
  indices = jnp.arange(x.shape[axis] * repeats, dtype=jnp.int32) // repeats
  return jnp.take(x, indices, axis=axis)


def _partial_rope(x, pos, G):
  """x: (B,H,S,D) head-first. Partial RoPE on first G['RD'] dims, half-rotation."""
  theta = G["THETA"]
  rd = G["RD"]
  inv = 1.0 / (theta ** (jnp.arange(0, rd, 2, dtype=jnp.float32) / rd))
  fr = pos[:, None].astype(jnp.float32) * inv[None, :]
  ch, sh = jnp.cos(fr), jnp.sin(fr)
  cos = jnp.concatenate([ch, ch], -1)[None, None, :, :].astype(x.dtype)
  sin = jnp.concatenate([sh, sh], -1)[None, None, :, :].astype(x.dtype)
  xr, xp = x[..., :rd], x[..., rd:]
  x1, x2 = xr[..., :rd // 2], xr[..., rd // 2:]
  rot = jnp.concatenate([-x2, x1], -1)
  return jnp.concatenate([xr * cos + rot * sin, xp], -1)


def jax_gdn_layer(hs, W, G):
  """GDN (linear_attention) decoder layer. hs: (B,S,H) bf16.
  Returns (layer_out, gdn_state_fp32, core_out, conv_out)."""
  B, S, HID = G["B"], G["S"], G["HID"]
  residual = hs
  hs = _rms1w(hs, W["input_layernorm.weight"], G["EPS"])
  qkv = hs @ W["linear_attn.in_proj_qkv.weight"].T
  z = (hs @ W["linear_attn.in_proj_z.weight"].T).reshape(B, S, G["H_V"], G["DV"])
  b = hs @ W["linear_attn.in_proj_b.weight"].T
  a = hs @ W["linear_attn.in_proj_a.weight"].T
  x = qkv.transpose(0, 2, 1)                       # (B,C,S)
  w = W["linear_attn.conv1d.weight"].astype(jnp.float32)   # (C,1,CONV_K)
  K = G["CONV_K"]
  xpad = jnp.pad(x.astype(jnp.float32), ((0, 0), (0, 0), (K - 1, 0)))  # fp32 (matches torch fp32 conv accumulate)
  conv_f32 = w[:, 0, 0][None, :, None] * xpad[:, :, 0:S]
  for tap in range(1, K):
    conv_f32 = conv_f32 + w[:, 0, tap][None, :, None] * xpad[:, :, tap:S + tap]
  # torch: F.conv1d(bf16) -> bf16 out (fp32 accum), then SiLU on the bf16 tensor
  # (opmath: fp32 from bf16, cast back). Emulate the intermediate bf16 rounding exactly.
  conv = jax.nn.silu(conv_f32.astype(hs.dtype).astype(jnp.float32)).astype(hs.dtype).transpose(0, 2, 1)  # (B,S,C) bf16
  q, k, v = jnp.split(conv, [G["KEY_DIM"], 2 * G["KEY_DIM"]], axis=-1)
  q = _repeat_interleave(q.reshape(B, S, G["H_K"], G["DK"]), G["REPEAT"], axis=2)
  k = _repeat_interleave(k.reshape(B, S, G["H_K"], G["DK"]), G["REPEAT"], axis=2)
  v = v.reshape(B, S, G["H_V"], G["DV"])
  g = -jnp.exp(W["linear_attn.A_log"].astype(jnp.float32)) * jax.nn.softplus(
      a.astype(jnp.float32) + W["linear_attn.dt_bias"].astype(jnp.float32))
  beta = _sigmoid(b)
  zero = jnp.zeros((B, G["H_V"], G["DK"], G["DV"]), jnp.float32)
  core_out, state = jax_chunk_gated_delta_rule(
      q, k, v, g, beta, chunk_size=G["CHUNK"], initial_state=zero,
      use_qk_norm_in_gdn=True, compute_dtype=jnp.float32)
  flat = _gdn_norm(core_out.reshape(-1, G["DV"]), W["linear_attn.norm.weight"],
                   z.reshape(-1, G["DV"]), G["EPS"])
  hs2 = flat.reshape(B, S, -1) @ W["linear_attn.out_proj.weight"].T
  hs = residual + hs2
  residual = hs
  hs = _rms1w(hs, W["post_attention_layernorm.weight"], G["EPS"])
  hs = residual + _mlp(hs, W, G)   # HF: hidden_states = residual + mlp(post_norm(hidden_states))
  return hs, state, core_out, conv


def jax_full_layer(hs, W, G, pos):
  """Full-attention decoder layer. Returns (layer_out, attn_post_gate, q_prerope, k_prerope)."""
  B, S = G["B"], G["S"]
  Q_H, KV_H, HD, rep = G["Q_H"], G["KV_H"], G["HD"], G["Q_H"] // G["KV_H"]
  residual = hs
  hs = _rms1w(hs, W["input_layernorm.weight"], G["EPS"])
  qg = (hs @ W["self_attn.q_proj.weight"].T).reshape(B, S, Q_H, HD * 2)
  qt, gate = jnp.split(qg, 2, axis=-1)
  kk = (hs @ W["self_attn.k_proj.weight"].T).reshape(B, S, KV_H, HD)
  vv = (hs @ W["self_attn.v_proj.weight"].T).reshape(B, S, KV_H, HD)
  qt = _rms1w(qt, W["self_attn.q_norm.weight"], G["EPS"])
  kk = _rms1w(kk, W["self_attn.k_norm.weight"], G["EPS"])
  qtr = qt.transpose(0, 2, 1, 3)                # head-first (B,H,S,D)
  ktr = kk.transpose(0, 2, 1, 3)
  qt_h = _partial_rope(qtr, pos, G)             # (B,H_q,S,D) bf16
  kk_h = _partial_rope(ktr, pos, G)
  vv_h = vv.transpose(0, 2, 1, 3)
  # Match HF eager dtype pipeline: bf16 GEMM (fp32 accum, bf16 out) * scale (exact
  # power of two, no rounding), + bf16 mask, softmax in fp32, cast bf16, bf16 GEMM @ V.
  scale = (jnp.float32(HD) ** -0.5).astype(hs.dtype)
  kkv = _repeat_interleave(kk_h, rep, axis=1)          # KV -> Q head axis
  vvp = _repeat_interleave(vv_h, rep, axis=1)
  logits = jnp.matmul(qt_h, kkv.swapaxes(-1, -2)) * scale   # bf16
  mask = (jnp.triu(jnp.ones((S, S), hs.dtype), k=1) * jnp.asarray(-1e9, dtype=hs.dtype))
  # softmax in fp32 (matches HF eager: bf16 logits -> fp32 softmax -> bf16)
  aw = jax.nn.softmax((logits + mask[None, None]).astype(jnp.float32), axis=-1).astype(hs.dtype)
  ov = jnp.matmul(aw, vvp)                      # bf16 GEMM
  ov = ov.transpose(0, 2, 1, 3).reshape(B, S, -1)
  ov = ov * _sigmoid(gate.reshape(B, S, -1))
  hs2 = ov @ W["self_attn.o_proj.weight"].T
  hs = residual + hs2
  residual = hs
  hs = _rms1w(hs, W["post_attention_layernorm.weight"], G["EPS"])
  hs = residual + _mlp(hs, W, G)   # HF: hidden_states = residual + mlp(post_norm(hidden_states))
  return hs, ov, qtr, ktr


def jax_gdn_decode(hs1, W, G, core_state, conv_state):
  """Single-token GDN decode. Returns (layer_out, state, conv_state_new, core_out)."""
  B = G["B"]
  Q_H, KV_H = G["Q_H"], G["KV_H"]
  residual = hs1
  hs = _rms1w(hs1, W["input_layernorm.weight"], G["EPS"])
  qkv = hs @ W["linear_attn.in_proj_qkv.weight"].T
  z = (hs @ W["linear_attn.in_proj_z.weight"].T).reshape(B, 1, G["H_V"], G["DV"])
  b = hs @ W["linear_attn.in_proj_b.weight"].T
  a = hs @ W["linear_attn.in_proj_a.weight"].T
  x = qkv.transpose(0, 2, 1)                       # (B,C,1)
  w = W["linear_attn.conv1d.weight"].astype(jnp.float32)   # (C,1,CONV_K)
  K = G["CONV_K"]
  # HF causal_conv1d_update: conv_state is (B,C,K)=last K RAW qkv tokens [s0..sK-1].
  buf = jnp.concatenate([conv_state, x], axis=2).astype(jnp.float32)  # (B,C,K+1) fp32
  conv_f32 = w[:, 0, 0][None, :, None] * buf[:, :, 1:2]
  for tap in range(1, K):
    conv_f32 = conv_f32 + w[:, 0, tap][None, :, None] * buf[:, :, tap + 1:tap + 2]
  # torch: F.conv1d(bf16) -> bf16 out, then SiLU on the bf16 tensor (opmath fp32, cast back)
  conv = jax.nn.silu(conv_f32.astype(hs1.dtype).astype(jnp.float32)).astype(hs1.dtype).transpose(0, 2, 1)  # (B,1,C) bf16
  new_conv_state = buf[:, :, -K:].astype(conv_state.dtype)            # (B,C,4) raw tokens
  q, k, v = jnp.split(conv, [G["KEY_DIM"], 2 * G["KEY_DIM"]], axis=-1)
  q = _repeat_interleave(q.reshape(B, 1, G["H_K"], G["DK"]), G["REPEAT"], axis=2)
  k = _repeat_interleave(k.reshape(B, 1, G["H_K"], G["DK"]), G["REPEAT"], axis=2)
  v = v.reshape(B, 1, G["H_V"], G["DV"])
  g = -jnp.exp(W["linear_attn.A_log"].astype(jnp.float32)) * jax.nn.softplus(
      a.astype(jnp.float32) + W["linear_attn.dt_bias"].astype(jnp.float32))
  beta = _sigmoid(b)
  core_out, state = jax_ar_gated_delta_rule(
      q, k, v, g, beta, initial_state=core_state,
      use_qk_norm_in_gdn=True, compute_dtype=jnp.float32)
  flat = _gdn_norm(core_out.reshape(-1, G["DV"]), W["linear_attn.norm.weight"],
                   z.reshape(-1, G["DV"]), G["EPS"])
  hs2 = flat.reshape(B, 1, -1) @ W["linear_attn.out_proj.weight"].T
  hs = residual + hs2
  residual = hs
  hs = _rms1w(hs, W["post_attention_layernorm.weight"], G["EPS"])
  hs = residual + _mlp(hs, W, G)   # HF: hidden_states = residual + mlp(post_norm(hidden_states))
  return hs, state, new_conv_state, core_out
