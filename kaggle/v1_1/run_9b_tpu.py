"""Single-session Kaggle TPU v5e-8 driver for Qwen3.5-9B (v1.1).

Loads the 9B checkpoint ONCE (tp=8, streamed), then runs:
  Phase A (act_dtype="fp32"): 512/1024 last-position logits, 496+16 cache
    consistency, and 6-prompt free-running greedy generation.
  Phase B (act_dtype="bf16", same sharded weights, zero reload): the same
    measurements plus BF16-vs-FP32 drift diagnostics.

Input IDs come from --ref-report when provided (fail-closed SHA check),
otherwise they are generated identically from the pinned tokenizer.

Every output is flushed + fsynced as soon as it exists, so a libtpu teardown
SIGABRT cannot lose results.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
from jax.sharding import Mesh

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_9b_ref import (  # noqa: E402  (light module; no heavy imports)
    MODEL_ID, REVISION, build_sequences, fsync_write_json, fsync_write_npz,
    load_prompt_cases, sha256_ids, topk)
import m3_1_kaggle as PACK  # noqa: E402
import m3_1_loader as LOADER  # noqa: E402
import qwen38_decode as DEC  # noqa: E402
import qwen38_generation as GEN  # noqa: E402
import qwen38_model as MODEL  # noqa: E402
from qwen_config import load_text_config  # noqa: E402

TP = 8
SEQ_LENGTHS = (512, 1024)
CACHE_PREFIX = 496
DECODE_STEPS = 16


def host_rss_gb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1e6
    except Exception:
        pass
    return -1.0


def hbm_snapshot():
    rows = []
    try:
        for d in jax.devices():
            st = d.memory_stats() or {}
            rows.append({"id": int(d.id),
                         "kind": d.device_kind,
                         "peak_bytes_in_use": int(st.get("peak_bytes_in_use", 0)),
                         "bytes_in_use": int(st.get("bytes_in_use", 0))})
    except Exception:
        pass
    return rows


def metrics(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    assert a.shape == b.shape, (a.shape, b.shape)
    d = np.abs(a - b)
    mrel = float(d.sum() / max(np.abs(b).sum(), 1e-30))
    cos = float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))
    top1 = bool(np.argmax(a) == np.argmax(b))
    ka = set(np.argpartition(a, -5)[-5:].tolist())
    kb = set(np.argpartition(b, -5)[-5:].tolist())
    top5 = len(ka & kb) == 5
    return {"mrel": mrel, "cosine": cos, "max_abs": float(d.max()),
            "top1_match": top1, "top5_match": top5}


def load_ids(ref_report, text_cases, tokenizer):
    if ref_report is not None:
        rep = json.loads(Path(ref_report).read_text(encoding="utf8"))
        seqs = {k: list(v["input_ids"]) for k, v in rep["sequences"].items()}
        gens = [{"id": g["id"], "input_ids": list(g["input_ids"]),
                 "sha256": g["sha256"]} for g in rep["generation_prompts"]]
        for k, v in rep["sequences"].items():
            assert sha256_ids(v["input_ids"]) == v["sha256"], f"ref seq {k} sha mismatch"
        for g in gens:
            assert sha256_ids(g["input_ids"]) == g["sha256"], f"ref prompt {g['id']} sha mismatch"
        return seqs, gens
    cases = load_prompt_cases(text_cases)
    built = build_sequences(tokenizer, cases)
    return built["sequences"], built["generation"]


def make_fns(params, G, mode):
    def last_body(p, ids):
        hs = MODEL.prefill_hidden(p, ids, G, act_dtype=mode)
        return hs[:, -1:, :] @ p["lm_head"]

    last_fn = jax.jit(last_body)

    def cache_body(p, ids, cap):
        return GEN.prefill_with_cache(p, ids, G, cache_capacity=cap,
                                      act_dtype=mode)
    cache_fn = jax.jit(cache_body, static_argnames=("cap",))

    traces = []

    def decode_body(p, token, pos, cache):
        traces.append(1)
        return DEC.decode_step(p, token, pos, cache, G, act_dtype=mode)

    step_fn = jax.jit(decode_body)
    return last_fn, cache_fn, step_fn, traces


def timed(fn, *args):
    began = time.monotonic()
    out = fn(*args)
    jax.block_until_ready(out)
    return out, time.monotonic() - began


def run_phase(params, G, mode, seqs, gens, max_new, eos_ids, full_report):
    last_fn, cache_fn, step_fn, traces = make_fns(params, G, mode)
    phase = {"prefill": {}, "generation": []}
    logits = {}

    for length in SEQ_LENGTHS:
        ids = jnp.asarray(np.asarray(seqs[str(length)], np.int32)[None, :])
        _ = last_fn(params, ids)  # warm compile
        vec, secs = timed(last_fn, params, ids)
        vec = np.asarray(vec[0, -1]).astype(np.float32)
        logits[f"logits_{length}" if mode == "fp32" else f"bf16_{length}"] = vec
        ids10, vals10 = topk(vec, 10)
        phase["prefill"][str(length)] = {
            "seconds": secs, "top10_ids": ids10, "top10_values": vals10}
        full_report[f"phase_{mode}"] = phase
        fsync_write_json(full_report["_report_path"], full_report)
        print(f"TPU9B_{mode}_PREFILL {length} {secs:.2f}s", flush=True)

    cap = max(SEQ_LENGTHS[0], max(len(g["input_ids"]) for g in gens) + max_new)
    ids512 = np.asarray(seqs["512"], np.int32)
    prefill_cache, t_pre = timed(cache_fn, params,
                                 jnp.asarray(ids512[:CACHE_PREFIX][None, :]), cap)
    del prefill_cache
    logits496, cache = cache_fn(params,
                                jnp.asarray(ids512[:CACHE_PREFIX][None, :]), cap)
    jax.block_until_ready(logits496)
    decode_secs = []
    for k in range(DECODE_STEPS):
        token = jnp.asarray([[int(ids512[CACHE_PREFIX + k])]], jnp.int32)
        pos = jnp.asarray(CACHE_PREFIX + k, jnp.int32)
        out, secs = timed(step_fn, params, token, pos, cache)
        logits, cache = out
        decode_secs.append(secs)
    cache_final = np.asarray(logits[0, -1]).astype(np.float32)
    logits[f"cache_final" if mode == "fp32" else f"bf16_cache_final"] = cache_final
    ref512 = logits["logits_512"]
    phase["cache"] = {"prefill_seconds": t_pre, "decode_seconds": decode_secs,
                      "trace_count": len(traces),
                      "metrics": metrics(cache_final, ref512)}

    for g in gens:
        ids = list(g["input_ids"])
        logits_p, cache = cache_fn(params,
                                   jnp.asarray(np.asarray(ids, np.int32)[None, :]),
                                   cap)
        jax.block_until_ready(logits_p)
        token = jnp.argmax(logits_p[:, -1], axis=-1).astype(jnp.int32)[:, None]
        generated, step_s = [], []
        for _ in range(max_new):
            pos = jnp.asarray(len(ids) + len(generated), jnp.int32)
            out, secs = timed(step_fn, params, token, pos, cache)
            logits_p, cache = out
            step_s.append(secs)
            token = jnp.argmax(logits_p[:, -1], axis=-1).astype(jnp.int32)[:, None]
            generated.append(int(token[0, 0]))
            if generated[-1] in eos_ids:
                break
        phase["generation"].append({
            "id": g["id"], "generated_ids": generated,
            "seconds": step_s,
            "stopped_on_eos": bool(generated and generated[-1] in eos_ids)})
        full_report[f"phase_{mode}"] = phase
        fsync_write_json(full_report["_report_path"], full_report)
        print(f"TPU9B_{mode}_GEN {g['id']} tokens={len(generated)}", flush=True)

    phase["decode_ms_per_token"] = (1000.0 * float(np.mean(decode_secs))
                                    if decode_secs else None)
    phase["trace_count"] = len(traces)
    full_report[f"phase_{mode}"] = phase
    fsync_write_json(full_report["_report_path"], full_report)
    return phase, logits


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--ref-report", type=Path, default=None)
    parser.add_argument("--text-cases", type=Path,
                        default=HERE.parent / "latest" / "text_acceptance.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    args = parser.parse_args(argv)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    report_path = out / "tpu_9b_report.json"
    report = {"status": "STARTING", "model_id": args.model_id,
              "revision": args.revision, "_report_path": str(report_path)}

    try:
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer

        dest = snapshot_download(
            args.model_id, revision=args.revision, local_dir="/tmp/9b_tpu_weights",
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])
        cfg_raw = json.loads((Path(dest) / "config.json").read_text(encoding="utf8"))
        cfg = load_text_config(cfg_raw, model_id=args.model_id,
                               revision=args.revision)
        assert cfg.model_id == args.model_id and cfg.revision == args.revision

        tokenizer = None
        if args.ref_report is None:
            tokenizer = AutoTokenizer.from_pretrained(dest)
        seqs, gens = load_ids(args.ref_report, args.text_cases, tokenizer)
        report["sequences"] = {
            k: {"input_ids": list(v), "sha256": sha256_ids(v)}
            for k, v in seqs.items()}
        report["generation_prompts"] = gens
        eos_ids = set(cfg.eos_token_ids)
        assert eos_ids, "no EOS ids"
        fsync_write_json(report_path, report)

        mesh = Mesh(np.asarray(jax.devices()).reshape(1, TP), ("data", "tp"))
        t0 = time.monotonic()
        flat, peak_rss = LOADER.stream_load(
            dest, str(Path(dest) / "model.safetensors.index.json"), mesh,
            kv_heads=cfg.num_key_value_heads, tp=TP)
        params = PACK.pack_params(flat, cfg)
        del flat
        G = MODEL.make_G(cfg, CHUNK=64)
        report["load"] = {"seconds": time.monotonic() - t0,
                          "host_rss_peak_gb": peak_rss,
                          "text_tensor_count": int(cfg.expected_text_tensor_count()),
                          "hbm_after_load": hbm_snapshot()}
        fsync_write_json(report_path, report)
        print("TPU9B_LOADED", flush=True)

        logits = {}
        for mode in ("fp32", "bf16"):
            phase, phase_logits = run_phase(
                params, G, mode, seqs, gens, args.max_new_tokens, eos_ids,
                report)
            logits.update(phase_logits)
            report[f"phase_{mode}"]["peak_hbm"] = hbm_snapshot()

        d512 = metrics(logits["logits_512"], logits["bf16_512"])
        d1024 = metrics(logits["logits_1024"], logits["bf16_1024"])
        fp32_tokens = [g["generated_ids"] for g in report["phase_fp32"]["generation"]]
        bf16_tokens = [g["generated_ids"] for g in report["phase_bf16"]["generation"]]
        match = sum(a == b for a, b in zip(fp32_tokens, bf16_tokens))
        report["phase_bf16"]["drift"] = {
            "512": d512, "1024": d1024,
            "token_match": f"{match}/{len(fp32_tokens)}"}
        report["decode_trace_count"] = max(
            report["phase_fp32"]["trace_count"],
            report["phase_bf16"]["trace_count"])
        report["elapsed_s"] = time.monotonic() - started
        report["status"] = "MEASUREMENTS_COMPLETE"
        fsync_write_json(report_path, report)

        npz = {k: v for k, v in logits.items()}
        fsync_write_npz(out / "tpu_9b_logits.npz", **npz)
        print("TPU9B_DONE", flush=True)
    except Exception as error:
        report.update(status="ERROR", error_type=type(error).__name__,
                      error=str(error))
        fsync_write_json(report_path, report)
        raise


if __name__ == "__main__":
    main()
