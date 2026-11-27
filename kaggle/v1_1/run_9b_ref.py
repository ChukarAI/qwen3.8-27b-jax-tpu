"""FP32 layer-streamed PyTorch reference for Qwen3.5/3.8 Dense (v1.1).

Runs the official HF Qwen3_5 modules in strict FP32 (TF32 off, highest matmul
precision) while loading ONE decoder layer at a time from the safetensors
shards, so it fits a single Kaggle T4 (16 GB) or CPU container (~32 GB) without
materializing the full weights.

Outputs (fsynced):
  * ref_<prefix>_logits.npz  — last-position FP32 logits for the configured sequences
  * ref_<prefix>_report.json — input IDs (exact), top-10 logits, 6-prompt greedy
                         outputs + per-step top-1/top-2 margins, timing, RSS/VRAM

Heavy imports are lazy so this module can be imported on CPU for contract tests.
"""
import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

DEFAULT_MODEL_ID = "Qwen/Qwen3.5-9B"
DEFAULT_REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
DEFAULT_SEQ_LENGTHS = (512, 1024)
DEFAULT_PREFIX = "ref_9b"
LAYER_PREFIX = "model.language_model.layers."


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_ids(ids):
    return sha256_bytes(np.asarray(ids, np.int32).tobytes())


def fsync_write_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    try:
        fd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def fsync_write_json(path, obj):
    fsync_write_bytes(path, json.dumps(obj, indent=2).encode("utf8"))


def fsync_write_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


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


def load_prompt_cases(path):
    data = json.loads(Path(path).read_text(encoding="utf8"))
    cases = data["cases"]
    ids = [c["id"] for c in cases]
    assert len(cases) == 6 and len(set(ids)) == 6, "expected 6 unique prompt cases"
    return cases


def parse_seq_lengths(value):
    lengths = tuple(int(part) for part in value.split(","))
    if (not lengths or any(length <= 0 for length in lengths)
            or len(set(lengths)) != len(lengths)):
        raise ValueError("sequence lengths must be unique positive integers")
    return lengths


def reference_text_config(config_dict):
    text = dict(config_dict.get("text_config", config_dict))
    if "tie_word_embeddings" in config_dict:
        text["tie_word_embeddings"] = bool(config_dict["tie_word_embeddings"])
    return text


def build_sequences(tokenizer, cases, seq_lengths=DEFAULT_SEQ_LENGTHS):
    """Deterministic ids for configured sequences and six generation prompts."""
    seq_lengths = tuple(seq_lengths)
    if not seq_lengths or any(length <= 0 for length in seq_lengths):
        raise ValueError("sequence lengths must be positive")
    per_case = []
    for case in cases:
        text = case.get("rendered_prompt") or case["prompt"]
        per_case.append(list(tokenizer(text, add_special_tokens=False)["input_ids"]))
    sep = list(tokenizer("\n", add_special_tokens=False)["input_ids"])
    assert len(sep) == 1, f"newline is not a single token: {sep}"
    sep_id = sep[0]
    base = []
    for ids in per_case:
        base.extend(ids)
        base.append(sep_id)
    base = np.asarray(base, np.int32)
    sequences = {}
    for length in seq_lengths:
        reps = (length + base.size - 1) // base.size
        ids = np.tile(base, reps)[:length].astype(np.int32)
        sequences[str(length)] = ids.tolist()
    generation = [
        {"id": case["id"], "input_ids": ids, "sha256": sha256_ids(ids)}
        for case, ids in zip(cases, per_case)]
    return {"separator_id": sep_id, "base_tokens": int(base.size),
            "sequences": sequences, "generation": generation}


class Streamed9BRef:
    """Official Qwen3_5 modules, FP32, one decoder layer resident at a time."""

    def __init__(self, shards_dir, index_path, text_config_dict, device="cpu",
                 verbose=True):
        import torch
        from transformers.models.qwen3_5 import Qwen3_5TextConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5DecoderLayer, Qwen3_5RMSNorm, Qwen3_5TextRotaryEmbedding)

        self.torch = torch
        self.device = torch.device(device)
        self.verbose = verbose
        self.shards_dir = str(shards_dir)
        idx = json.loads(Path(index_path).read_text(encoding="utf8"))
        self.weight_map = idx["weight_map"]
        cfg = Qwen3_5TextConfig.from_dict(dict(text_config_dict))
        cfg._attn_implementation = "eager"
        self.config = cfg

        prev = torch.get_default_dtype()
        torch.set_default_dtype(torch.float32)
        self.embed = torch.nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.final_norm = Qwen3_5RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.lm_head = torch.nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.rotary = Qwen3_5TextRotaryEmbedding(cfg)
        self._modules_by_type = {}
        torch.set_default_dtype(prev)
        self.embed.eval(); self.final_norm.eval(); self.lm_head.eval()
        self._load_toplevel()
        self.embed.to(self.device)
        self.final_norm.to(self.device)
        self.lm_head.to(self.device)
        self.rotary.to(self.device)

    def _load_toplevel(self):
        from safetensors import safe_open
        torch = self.torch
        tie_embeddings = getattr(self.config, "tie_word_embeddings", False)
        pairs = {
            "model.language_model.embed_tokens.weight": self.embed.weight,
            "model.language_model.norm.weight": self.final_norm.weight,
        }
        if not tie_embeddings:
            pairs["lm_head.weight"] = self.lm_head.weight

        by_shard = {}
        for k, p in pairs.items():
            by_shard.setdefault(self.weight_map[k], []).append((k, p))
        with torch.no_grad():
            for shard, items in by_shard.items():
                with safe_open(os.path.join(self.shards_dir, shard),
                               framework="pt", device="cpu") as f:
                    for k, p in items:
                        t = f.get_tensor(k)
                        assert tuple(t.shape) == tuple(p.shape), (k, t.shape, p.shape)
                        p.copy_(t)  # bf16 -> fp32
                        del t
        gc.collect()

        if not tie_embeddings:
            d = float((self.lm_head.weight.float()
                       - self.embed.weight.float()).abs().max())
            assert d > 0, "lm_head identical to embed_tokens (unexpected tie)"
            if self.verbose:
                print(f"[ref] toplevel loaded (|lm_head-embed| {d:.3f}), "
                      f"RSS {rss_gb():.1f} GB", flush=True)
        else:
            # Tie lm_head to embed_tokens
            self.lm_head.weight = self.embed.weight
            if self.verbose:
                print(f"[ref] toplevel loaded (tied embeddings), "
                      f"RSS {rss_gb():.1f} GB", flush=True)

    def _module_for(self, i):
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5DecoderLayer)
        torch = self.torch
        lt = self.config.layer_types[i]
        key = "full" if lt == "full_attention" else "gdn"
        if key not in self._modules_by_type:
            prev = torch.get_default_dtype()
            torch.set_default_dtype(torch.float32)
            m = Qwen3_5DecoderLayer(self.config, layer_idx=i)
            torch.set_default_dtype(prev)
            m.eval()
            m.to(self.device)
            self._modules_by_type[key] = m
        m = self._modules_by_type[key]
        assert m.block_type == lt
        if key == "full":
            m.self_attn.layer_idx = i
        else:
            m.linear_attn.layer_idx = i
        return m

    def _load_layer(self, i, module):
        from safetensors import safe_open
        torch = self.torch
        pfx = f"{LAYER_PREFIX}{i}."
        names = {k: v for k, v in self.weight_map.items() if k.startswith(pfx)}
        sd = module.state_dict()
        by_shard = {}
        for k, shard in names.items():
            by_shard.setdefault(shard, []).append(k)
        n = 0
        with torch.no_grad():
            for shard, keys in by_shard.items():
                with safe_open(os.path.join(self.shards_dir, shard),
                               framework="pt", device="cpu") as f:
                    for k in keys:
                        attr = k[len(pfx):]
                        t = f.get_tensor(k)
                        assert tuple(t.shape) == tuple(sd[attr].shape), (k, t.shape)
                        sd[attr].copy_(t)
                        del t
                        n += 1
        gc.collect()
        return n

    def _release(self, module):
        with self.torch.no_grad():
            for p in module.parameters():
                p.zero_()
        gc.collect()

    def hidden(self, input_ids):
        from transformers.masking_utils import (create_causal_mask,
                                                create_recurrent_attention_mask)
        torch = self.torch
        with torch.no_grad():
            ids = torch.as_tensor(np.asarray(input_ids), dtype=torch.long,
                                  device=self.device)
            hs = self.embed(ids)
            B, S, _ = hs.shape
            position_ids = torch.arange(S, device=self.device).unsqueeze(0)
            position_embeddings = self.rotary(hs, position_ids)
            full_mask = create_causal_mask(
                config=self.config, inputs_embeds=hs, attention_mask=None,
                past_key_values=None, position_ids=position_ids)
            rec_mask = create_recurrent_attention_mask(
                config=self.config, inputs_embeds=hs, attention_mask=None,
                past_key_values=None, position_ids=position_ids)
            for i in range(self.config.num_hidden_layers):
                module = self._module_for(i)
                n = self._load_layer(i, module)
                if self.verbose and (i % 8 == 0 or i == self.config.num_hidden_layers - 1):
                    print(f"[ref] layer {i:2d} "
                          f"{'FULL' if self.config.layer_types[i] == 'full_attention' else 'GDN '}"
                          f" loaded {n} tensors, RSS {rss_gb():.1f} GB", flush=True)
                mask = full_mask if self.config.layer_types[i] == "full_attention" else rec_mask
                out = module(hs, position_embeddings=position_embeddings,
                             attention_mask=mask, position_ids=position_ids,
                             past_key_values=None, use_cache=False)
                hs = out[0] if isinstance(out, tuple) else out
                self._release(module)
            return self.final_norm(hs)

    def last_logits(self, input_ids):
        torch = self.torch
        with torch.no_grad():
            hs = self.hidden(input_ids)
            logits = self.lm_head(hs[:, -1:, :].float())
            return logits[0, -1].float().cpu().numpy()


def topk(ids_values, k):
    vals = np.asarray(ids_values, np.float64)
    idx = np.argpartition(vals, -k)[-k:]
    idx = idx[np.argsort(vals[idx])[::-1]]
    return [int(i) for i in idx], [float(vals[i]) for i in idx]


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--output-prefix", default=DEFAULT_PREFIX)
    parser.add_argument("--seq-lengths", type=str, default=",".join(map(str, DEFAULT_SEQ_LENGTHS)))
    parser.add_argument("--text-cases", type=Path,
                        default=Path(__file__).resolve().parent.parent
                        / "latest" / "text_acceptance.json")
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--device", default="auto",
                        choices=["auto", "cpu", "cuda"])
    parser.add_argument("--local-dir", type=str, default="/tmp/weights")
    args = parser.parse_args(argv)

    try:
        seq_lengths = parse_seq_lengths(args.seq_lengths)
    except ValueError as error:
        parser.error(str(error))
    if not args.output_prefix or Path(args.output_prefix).name != args.output_prefix:
        parser.error("--output-prefix must be a filename stem")
    output_prefix = args.output_prefix

    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    torch.set_float32_matmul_precision("highest")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats()

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    dest = snapshot_download(
        args.model_id, revision=args.revision, local_dir=args.local_dir,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])
    index = Path(dest) / "model.safetensors.index.json"
    cfg_raw = json.loads((Path(dest) / "config.json").read_text(encoding="utf8"))
    text_cfg = reference_text_config(cfg_raw)
    tokenizer = AutoTokenizer.from_pretrained(dest)
    cases = load_prompt_cases(args.text_cases)
    seq = build_sequences(tokenizer, cases, seq_lengths)

    eos_ids = set()
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from qwen_config import resolve_eos_token_ids
        cfg_raw = json.loads((Path(dest) / "config.json").read_text(encoding="utf8"))
        eos_ids = set(resolve_eos_token_ids(cfg_raw, None, tokenizer))
    except Exception:
        if tokenizer.eos_token_id is not None:
            eos_ids = {int(tokenizer.eos_token_id)}
    assert eos_ids, "no EOS ids resolved"

    ref = Streamed9BRef(dest, index, text_cfg, device=device)
    report = {
        "status": "STARTING",
        "model_id": args.model_id,
        "revision": args.revision,
        "reference": {"framework": "official HF Qwen3_5 modules, layer-streamed",
                      "dtype": "float32", "tf32": False,
                      "weights": "BF16 checkpoint cast to FP32"},
        "environment": {"device": device, "torch": torch.__version__,
                        "transformers": transformers.__version__,
                        "python": sys.version},
        "prompt_construction": {"separator_id": seq["separator_id"],
                                "base_tokens": seq["base_tokens"],
                                "lengths": list(seq_lengths)},
        "sequences": {
            str(length): {"input_ids": seq["sequences"][str(length)],
                          "sha256": sha256_ids(seq["sequences"][str(length)])}
            for length in seq_lengths},
        "generation_prompts": seq["generation"],
    }
    fsync_write_json(out / f"{output_prefix}_report.json", report)

    logits = {}
    timing = {}
    for length in seq_lengths:
        ids = np.asarray(seq["sequences"][str(length)], np.int32)[None, :]
        began = time.monotonic()
        vec = ref.last_logits(ids)
        timing[f"prefill_{length}_s"] = time.monotonic() - began
        logits[f"logits_{length}"] = vec.astype(np.float32)
        ids10, vals10 = topk(vec, 10)
        report.setdefault("logits", {})[str(length)] = {
            "file": f"{output_prefix}_logits.npz", "key": f"logits_{length}",
            "top10_ids": ids10, "top10_values": vals10,
            "mrel_note": "last-position vector, float32",
        }
        fsync_write_json(out / f"{output_prefix}_report.json", report)
        print(f"REF_PREFILL {length} {timing[f'prefill_{length}_s']:.1f}s", flush=True)

    fsync_write_npz(out / f"{output_prefix}_logits.npz", **logits)

    gen_rows = []
    for gp in seq["generation"]:
        ids = list(gp["input_ids"])
        generated, margins, steps_s = [], [], []
        for _ in range(args.max_new_tokens):
            began = time.monotonic()
            vec = ref.last_logits(np.asarray(ids, np.int32)[None, :])
            steps_s.append(time.monotonic() - began)
            top2 = topk(vec, 2)
            margins.append(float(top2[1][0] - top2[1][1]) if len(top2[1]) > 1 else 0.0)
            nxt = int(np.argmax(vec))
            generated.append(nxt)
            ids.append(nxt)
            if nxt in eos_ids:
                break
        row = {"id": gp["id"], "input_sha256": gp["sha256"],
               "generated_ids": generated, "margins": margins,
               "seconds": steps_s,
               "stopped_on_eos": bool(generated and generated[-1] in eos_ids)}
        gen_rows.append(row)
        print(f"REF_GEN {gp['id']} tokens={len(generated)}", flush=True)
    report["generation"] = gen_rows
    report["timing"] = timing
    report["peak_host_rss_gb"] = peak_rss_gb()
    report["peak_vram_gb"] = (torch.cuda.max_memory_allocated() / 1e9
                              if device == "cuda" else None)
    report["elapsed_s"] = time.monotonic() - started
    report["status"] = "MEASUREMENTS_COMPLETE"
    fsync_write_json(out / f"{output_prefix}_report.json", report)
    print("REF_DONE", flush=True)


if __name__ == "__main__":
    main()
