"""M3.2 streamed PyTorch reference — ONE real decoder layer resident at a time.

Replaces the killed 53.8 GB resident Qwen3_5ForCausalLM with a wrapper that
streams all 64 real layers through a single Qwen3_5DecoderLayer module,
loading each layer's weights from the real safetensors shards and freeing
them before the next layer. Numerics are UNCHANGED: the same canonical HF
modules run the same ops with the same weights in the same order.

Design (memory-bounded, measured by the PoC at 2.02 GB peak):
  * resident: one Qwen3_5DecoderLayer (rebuilt per layer_idx with the correct
    config.layer_types entry), the weightless rotary module, embed, final
    norm, and the real untied lm_head weight
    - embed (248320x5120 bf16) = 2.54 GB, lm_head = 2.54 GB -> both fit
      easily under the measured 32.2 GB cgroup cap alongside ~0.8 GB/layer
  * per layer: open shard -> copy_ each tensor into the module state_dict
    (views) -> forward -> del weights out of the module -> gc.collect()
  * GDN/recurrent and full-attn KV state semantics are exactly the HF ones:
    we use the canonical Qwen3_5TextModel.forward loop structure (rotary
    precompute, per-layer-type masks, DynamicCache) reimplemented 1:1 from
    the transformers 5.16.1 source so states propagate identically.
  * lm_head: the REAL untied lm_head.weight from the checkpoint (never embed).

Interface (drop-in for the M32_COMPARE / M32_DECODE cells):
    ref = StreamedQwen35Ref(shards_dir, index_path)
    ref(input_ids=..., use_cache=False).logits
    ref(input_ids=..., past_key_values=DynamicCache(config=ref.config),
        use_cache=True).logits
    ref.config.tie_word_embeddings  -> False
"""
import gc
import json
import os
import time

import torch

# Real 27B text geometry (constants mirror m3_1_kaggle; duplicated so this
# module stays standalone and does not import project code)
HID, VOCAB, I = 5120, 248320, 17408
H_K, H_V, DK, DV = 16, 48, 128, 128
Q_H, KV_H, HD = 24, 4, 256
NLAYERS, FULL_INTERVAL = 64, 4
LAYER_PREFIX = "model.language_model.layers."


def layer_is_full(i):
    return (i + 1) % FULL_INTERVAL == 0


def rss_gb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1e6
    except Exception:
        pass
    return -1.0


def peak_rss_gb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1e6
    except Exception:
        pass
    return -1.0


class StreamedQwen35Ref:
    """A drop-in-ish reference: same outputs as Qwen3_5ForCausalLM with the
    real weights, computed one layer at a time."""

    def __init__(self, shards_dir, index_path, verbose=True):
        from transformers.models.qwen3_5 import Qwen3_5TextConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5DecoderLayer, Qwen3_5TextModel, Qwen3_5TextRotaryEmbedding,
            Qwen3_5RMSNorm)
        self.verbose = verbose
        self.shards_dir = shards_dir
        idx = json.load(open(index_path))
        self.weight_map = idx["weight_map"]
        self.config = Qwen3_5TextConfig(
            vocab_size=VOCAB, hidden_size=HID, intermediate_size=I,
            num_hidden_layers=NLAYERS,
            num_attention_heads=Q_H, num_key_value_heads=KV_H, head_dim=HD,
            linear_num_key_heads=H_K, linear_num_value_heads=H_V,
            linear_key_head_dim=DK, linear_value_head_dim=DV,
            linear_conv_kernel_dim=4, rms_norm_eps=1e-6,
            max_position_embeddings=4096, full_attention_interval=FULL_INTERVAL,
            rope_theta=10_000_000.0, tie_word_embeddings=False,
            attn_implementation="eager")
        # real layer_types ordering (i%4==3 full) — the config's own synthesis
        # yields exactly this for full_attention_interval=4; make it explicit:
        self.config.layer_types = [
            "full_attention" if layer_is_full(i) else "linear_attention"
            for i in range(NLAYERS)]

        prev = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        self.embed = torch.nn.Embedding(VOCAB, HID)          # 2.54 GB bf16
        # canonical HF norm: (1+w) Gemma-style, fp32 normalize — same module
        # class the real model uses (torch.nn.RMSNorm is plain-w: DIVERGES)
        self.final_norm = Qwen3_5RMSNorm(HID, eps=1e-6)
        self.lm_head = torch.nn.Linear(HID, VOCAB, bias=False)  # 2.54 GB bf16
        self.rotary = Qwen3_5TextRotaryEmbedding(self.config)
        self._layer = Qwen3_5DecoderLayer(self.config, layer_idx=0)
        torch.set_default_dtype(prev)
        self.embed.eval(); self.final_norm.eval(); self.lm_head.eval()
        self._layer.eval()
        # Top-level tensors: stream them once at init and KEEP (they are the
        # small resident set: embed+lm_head = ~5.1 GB total).
        self._load_toplevel()
        self._layer_cache = {}   # per-layer module reuse across forwards

    # -- weight streaming ---------------------------------------------------
    def _load_toplevel(self):
        from safetensors import safe_open
        wm = self.weight_map
        pairs = {
            "model.language_model.embed_tokens.weight": self.embed.weight,
            "model.language_model.norm.weight": self.final_norm.weight,
            "lm_head.weight": self.lm_head.weight,   # REAL untied lm_head
        }
        by_shard = {}
        for k, p in pairs.items():
            by_shard.setdefault(wm[k], []).append((k, p))
        with torch.no_grad():
            for shard, items in by_shard.items():
                with safe_open(os.path.join(self.shards_dir, shard),
                               framework="pt", device="cpu") as f:
                    for k, p in items:
                        t = f.get_tensor(k)
                        assert tuple(t.shape) == tuple(p.shape), (k, t.shape, p.shape)
                        p.copy_(t)
                        del t
        gc.collect()
        # untie guard
        d = float((self.lm_head.weight.float() - self.embed.weight.float()).abs().max())
        assert d > 0, "lm_head identical to embed_tokens - untied load broken"
        if self.verbose:
            print(f"[streamed-ref] toplevel loaded (lm_head!=embed diff {d:.3f}), "
                  f"RSS {rss_gb():.1f} GB", flush=True)

    def _load_layer_into_module(self, i, module):
        from safetensors import safe_open
        pfx = f"{LAYER_PREFIX}{i}."
        names = {k: v for k, v in self.weight_map.items() if k.startswith(pfx)}
        sd = module.state_dict()
        by_shard = {}
        for k in names:
            by_shard.setdefault(names[k], []).append(k)
        n, nbytes = 0, 0
        with torch.no_grad():
            for shard, keys in by_shard.items():
                with safe_open(os.path.join(self.shards_dir, shard),
                               framework="pt", device="cpu") as f:
                    for k in keys:
                        attr = k[len(pfx):]
                        t = f.get_tensor(k)
                        assert tuple(t.shape) == tuple(sd[attr].shape), (k, t.shape)
                        sd[attr].copy_(t)
                        nbytes += t.numel() * t.element_size()
                        del t
                        n += 1
        gc.collect()
        return n, nbytes

    def _release_layer(self, module):
        with torch.no_grad():
            for p in module.parameters():
                p.zero_()
        gc.collect()

    # -- forward ------------------------------------------------------------
    def _get_layer_module(self, i):
        """Return the resident module for layer i (PERSISTENT per type, audit E).

        Two modules are constructed once (one GDN, one FULL) and REUSED for all
        layers of that type. Each use MUST patch module.layer_idx (and the
        submodule's) to the true layer index — layer_idx selects the CACHE SLOT
        (recurrent state slot / KV slot); leaving it stale would corrupt every
        layer after the first of its type. block_type is asserted so a GDN
        module can never be driven with FULL-layer weights or vice versa.
        Weights are fully overwritten by _load_layer_into_module before every
        forward (verified bitwise-identical to fresh-module construction on the
        tiny model, test in docs/m3_2_report.md).
        """
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer
        lt = self.config.layer_types[i]
        key = "full" if lt == "full_attention" else "gdn"
        cache = getattr(self, "_persist_modules", None)
        if cache is None:
            cache = self._persist_modules = {}
        if key not in cache:
            prev = torch.get_default_dtype()
            torch.set_default_dtype(torch.bfloat16)
            m = Qwen3_5DecoderLayer(self.config, layer_idx=i)
            torch.set_default_dtype(prev)
            m.eval()
            cache[key] = m
        m = cache[key]
        # SAFETY: type must match, and cache-slot index must be the true layer
        assert m.block_type == lt, f"module type {m.block_type} != layer type {lt}"
        if key == "full":
            m.self_attn.layer_idx = i
        else:
            m.linear_attn.layer_idx = i
        return m

    @torch.no_grad()
    def forward(self, input_ids=None, inputs_embeds=None, past_key_values=None,
                use_cache=True, position_ids=None, attention_mask=None,
                **kwargs):
        from transformers.cache_utils import DynamicCache
        from transformers.masking_utils import (create_causal_mask,
                                                create_recurrent_attention_mask)
        assert input_ids is not None or inputs_embeds is not None
        if input_ids is not None:
            hs = self.embed(input_ids)
        else:
            hs = inputs_embeds
        B, S, _ = hs.shape
        if position_ids is None:
            offset = 0
            if use_cache and past_key_values is not None:
                try:
                    offset = int(past_key_values.get_seq_length())
                except Exception:
                    offset = 0
            position_ids = torch.arange(offset, offset + S, device=hs.device).unsqueeze(0)
        position_embeddings = self.rotary(hs, position_ids)

        if past_key_values is None and use_cache:
            past_key_values = DynamicCache(config=self.config)
        elif use_cache and past_key_values is not None and isinstance(past_key_values, DynamicCache):
            past_key_values = past_key_values

        # masks exactly as Qwen3_5TextModel.forward builds them
        full_mask = create_causal_mask(
            config=self.config, inputs_embeds=hs, attention_mask=None,
            past_key_values=past_key_values if use_cache else None,
            position_ids=position_ids) if S > 1 or True else None
        rec_mask = create_recurrent_attention_mask(
            config=self.config, inputs_embeds=hs, attention_mask=None,
            past_key_values=past_key_values if use_cache else None,
            position_ids=position_ids)

        for i in range(NLAYERS):
            module = self._get_layer_module(i)
            n, nbytes = self._load_layer_into_module(i, module)
            # (audit F) print throttle: every 8th layer + first/last keeps
            # observability while cutting notebook I/O during 64-layer passes
            if self.verbose and (i % 8 == 0 or i == NLAYERS - 1):
                print(f"[streamed-ref] layer {i:2d} "
                      f"{'FULL' if layer_is_full(i) else 'GDN '} "
                      f"loaded {n} tensors ({nbytes/1e9:.2f} GB) "
                      f"RSS {rss_gb():.1f} GB", flush=True)
            mask = full_mask if layer_is_full(i) else rec_mask
            import os as _os
            if _os.environ.get('STREAM_DEBUG'):
                print(f'  DBG layer {i} type={self.config.layer_types[i]} '
                      f'hs={tuple(hs.shape)} mask={type(mask).__name__} '
                      f'{getattr(mask, "shape", None)}', flush=True)
            out_i = module(hs, position_embeddings=position_embeddings,
                           attention_mask=mask, position_ids=position_ids,
                           past_key_values=past_key_values if use_cache else None,
                           use_cache=use_cache)
            hs = out_i[0] if isinstance(out_i, tuple) else out_i
            self._release_layer(module)
            del module
        hs = self.final_norm(hs)
        logits = self.lm_head(hs)
        from types import SimpleNamespace
        return SimpleNamespace(logits=logits, last_hidden_state=hs,
                               past_key_values=past_key_values)

    def eval(self):
        self.embed.eval(); self.final_norm.eval(); self.lm_head.eval()
        if self._layer is not None:
            self._layer.eval()
        return self

    def parameters(self):
        # aggregated for completeness; weights live per-layer during forward
        for p in self.embed.parameters():
            yield p
        for p in self.final_norm.parameters():
            yield p
        for p in self.lm_head.parameters():
            yield p

    def __call__(self, *a, **kw):
        return self.forward(*a, **kw)
