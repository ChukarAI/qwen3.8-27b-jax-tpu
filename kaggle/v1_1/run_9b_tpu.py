"""Kaggle TPU driver for config-driven Qwen3.5/3.8 Dense models (v1.1).

Loads the selected checkpoint once, then runs FP32 and BF16 measurements on
the same sharded weights. Outputs are flushed and fsynced as soon as they exist
so a libtpu teardown failure cannot lose completed measurements.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_9b_ref import (  # noqa: E402
    DEFAULT_MODEL_ID, DEFAULT_REVISION, DEFAULT_SEQ_LENGTHS,
    build_sequences, fsync_write_json, fsync_write_npz, load_prompt_cases,
    parse_seq_lengths, sha256_ids, topk)
import m3_1_kaggle as PACK  # noqa: E402
import m3_1_loader as LOADER  # noqa: E402
import qwen38_decode as DEC  # noqa: E402
import qwen38_generation as GEN  # noqa: E402
import qwen38_model as MODEL  # noqa: E402
from qwen_config import load_text_config  # noqa: E402

DEFAULT_TP = 8
DEFAULT_CACHE_PREFIX = 496
DEFAULT_DECODE_STEPS = 16
DEFAULT_PREFIX = "tpu_9b"


def hbm_snapshot():
    rows = []
    try:
        for device in jax.devices():
            stats = device.memory_stats() or {}
            rows.append({"id": int(device.id),
                         "kind": device.device_kind,
                         "peak_bytes_in_use": int(stats.get("peak_bytes_in_use", 0)),
                         "bytes_in_use": int(stats.get("bytes_in_use", 0))})
    except Exception:
        pass
    return rows


def metrics(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    assert a.shape == b.shape, (a.shape, b.shape)
    delta = np.abs(a - b)
    mrel = float(delta.sum() / max(np.abs(b).sum(), 1e-30))
    cosine = float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))
    top1 = bool(np.argmax(a) == np.argmax(b))
    top5_a = set(np.argpartition(a, -5)[-5:].tolist())
    top5_b = set(np.argpartition(b, -5)[-5:].tolist())
    return {"mrel": mrel, "cosine": cosine, "max_abs": float(delta.max()),
            "top1_match": top1, "top5_match": len(top5_a & top5_b) == 5}


def load_ids(ref_report, text_cases, tokenizer, seq_lengths, model_id, revision):
    expected_keys = {str(length) for length in seq_lengths}
    if ref_report is not None:
        report = json.loads(Path(ref_report).read_text(encoding="utf8"))
        if report.get("status") != "MEASUREMENTS_COMPLETE":
            raise ValueError("reference report is not MEASUREMENTS_COMPLETE")
        if (report.get("model_id") != model_id
                or report.get("revision") != revision):
            raise ValueError("reference report model_id/revision mismatch")
        seqs = {key: list(value["input_ids"])
                for key, value in report["sequences"].items()}
        gens = [{"id": item["id"], "input_ids": list(item["input_ids"]),
                 "sha256": item["sha256"]}
                for item in report["generation_prompts"]]
        if set(seqs) != expected_keys:
            raise ValueError(f"reference sequence keys {sorted(seqs)} != {sorted(expected_keys)}")
        for length in seq_lengths:
            if len(seqs[str(length)]) != length:
                raise ValueError(f"reference sequence {length} has wrong length")
        for key, ids in seqs.items():
            if report["sequences"][key]["sha256"] != sha256_ids(ids):
                raise ValueError(f"reference sequence {key} sha mismatch")
    else:
        cases = load_prompt_cases(text_cases)
        built = build_sequences(tokenizer, cases, seq_lengths)
        seqs = built["sequences"]
        gens = built["generation"]

    ids = [item["id"] for item in gens]
    if len(gens) != 6 or len(set(ids)) != 6:
        raise ValueError("expected six unique generation prompts")
    for item in gens:
        if item["sha256"] != sha256_ids(item["input_ids"]):
            raise ValueError(f"reference prompt {item['id']} sha mismatch")
    return seqs, gens


def make_fns(params, geometry, mode):
    def last_body(p, ids):
        hidden = MODEL.prefill_hidden(p, ids, geometry, act_dtype=mode)
        return hidden[:, -1:, :] @ p["lm_head"]

    last_fn = jax.jit(last_body)

    def cache_body(p, ids, cap):
        return GEN.prefill_with_cache(p, ids, geometry, cache_capacity=cap,
                                      act_dtype=mode)

    cache_fn = jax.jit(cache_body, static_argnames=("cap",))
    traces = []

    def decode_body(p, token, pos, cache):
        return DEC.decode_step(p, token, pos, cache, geometry, act_dtype=mode)

    step_fn = jax.jit(decode_body)

    def traced_step(*args):
        out = step_fn(*args)
        if not traces:
            traces.append(1)
        return out

    return last_fn, cache_fn, traced_step, traces


def timed(fn, *args):
    began = time.monotonic()
    out = fn(*args)
    jax.block_until_ready(out)
    return out, time.monotonic() - began


def run_phase(params, geometry, mode, seqs, gens, max_new, eos_ids,
              full_report, seq_lengths, cache_prefix, decode_steps):
    last_fn, cache_fn, step_fn, traces = make_fns(params, geometry, mode)
    phase = {"prefill": {}, "generation": []}
    logits = {}
    first_length = seq_lengths[0]
    cap = max(max(seq_lengths), max(len(item["input_ids"]) for item in gens) + max_new)

    for length in seq_lengths:
        ids = jnp.asarray(np.asarray(seqs[str(length)], np.int32)[None, :])
        last_fn(params, ids)
        vec, seconds = timed(last_fn, params, ids)
        vec = np.asarray(vec[0, -1]).astype(np.float32)
        key = f"logits_{length}" if mode == "fp32" else f"bf16_{length}"
        logits[key] = vec
        ids10, values10 = topk(vec, 10)
        phase["prefill"][str(length)] = {
            "seconds": seconds, "top10_ids": ids10, "top10_values": values10}
        full_report[f"phase_{mode}"] = phase
        fsync_write_json(full_report["_report_path"], full_report)
        print(f"TPU_{mode}_PREFILL {length} {seconds:.2f}s", flush=True)

    ids_first = np.asarray(seqs[str(first_length)], np.int32)
    prefill_out, prefill_seconds = timed(
        cache_fn, params, jnp.asarray(ids_first[:cache_prefix][None, :]), cap)
    step_logits, cache = prefill_out
    jax.block_until_ready(step_logits)
    decode_seconds = []
    for index in range(decode_steps):
        token = jnp.asarray([[int(ids_first[cache_prefix + index])]], jnp.int32)
        position = jnp.asarray(cache_prefix + index, jnp.int32)
        out, seconds = timed(step_fn, params, token, position, cache)
        step_logits, cache = out
        decode_seconds.append(seconds)
    cache_final = np.asarray(step_logits[0, -1]).astype(np.float32)
    cache_key = "cache_final" if mode == "fp32" else "bf16_cache_final"
    logits[cache_key] = cache_final
    reference_key = (f"logits_{first_length}" if mode == "fp32"
                     else f"bf16_{first_length}")
    phase["cache"] = {
        "sequence_length": first_length,
        "cache_prefix": cache_prefix,
        "decode_steps": decode_steps,
        "prefill_seconds": prefill_seconds,
        "decode_seconds": decode_seconds,
        "trace_count": len(traces),
        "metrics": metrics(cache_final, logits[reference_key])}

    for item in gens:
        ids = list(item["input_ids"])
        generated, step_seconds = [], []
        if max_new:
            prefill_out, prompt_seconds = timed(
                cache_fn, params,
                jnp.asarray(np.asarray(ids, np.int32)[None, :]), cap)
            prefill_logits, cache = prefill_out
            token = jnp.argmax(prefill_logits[:, -1], axis=-1).astype(jnp.int32)[:, None]
            generated.append(int(token[0, 0]))
            step_seconds.append(prompt_seconds)
            while len(generated) < max_new and generated[-1] not in eos_ids:
                position = jnp.asarray(len(ids) + len(generated) - 1, jnp.int32)
                out, seconds = timed(step_fn, params, token, position, cache)
                prefill_logits, cache = out
                step_seconds.append(seconds)
                token = jnp.argmax(prefill_logits[:, -1], axis=-1).astype(jnp.int32)[:, None]
                generated.append(int(token[0, 0]))
        phase["generation"].append({
            "id": item["id"], "generated_ids": generated,
            "seconds": step_seconds,
            "stopped_on_eos": bool(generated and generated[-1] in eos_ids)})
        full_report[f"phase_{mode}"] = phase
        fsync_write_json(full_report["_report_path"], full_report)
        print(f"TPU_{mode}_GEN {item['id']} tokens={len(generated)}", flush=True)

    phase["decode_ms_per_token"] = (1000.0 * float(np.mean(decode_seconds))
                                    if decode_seconds else None)
    phase["trace_count"] = len(traces)
    full_report[f"phase_{mode}"] = phase
    fsync_write_json(full_report["_report_path"], full_report)
    return phase, logits


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--tp", type=int, default=DEFAULT_TP)
    parser.add_argument("--ref-report", type=Path, default=None)
    parser.add_argument("--text-cases", type=Path,
                        default=HERE.parent / "latest" / "text_acceptance.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--output-prefix", default=DEFAULT_PREFIX)
    parser.add_argument("--seq-lengths", type=str,
                        default=",".join(map(str, DEFAULT_SEQ_LENGTHS)))
    parser.add_argument("--cache-prefix", type=int, default=DEFAULT_CACHE_PREFIX)
    parser.add_argument("--decode-steps", type=int, default=DEFAULT_DECODE_STEPS)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--local-dir", type=str, default="/tmp/weights")
    args = parser.parse_args(argv)

    try:
        seq_lengths = parse_seq_lengths(args.seq_lengths)
    except ValueError as error:
        parser.error(str(error))
    if args.tp <= 0:
        parser.error("--tp must be positive")
    if args.cache_prefix <= 0 or args.decode_steps <= 0:
        parser.error("--cache-prefix and --decode-steps must be positive")
    if seq_lengths[0] != args.cache_prefix + args.decode_steps:
        parser.error("first sequence length must equal cache-prefix + decode-steps")
    if args.max_new_tokens < 0:
        parser.error("--max-new-tokens must be nonnegative")
    if not args.output_prefix or Path(args.output_prefix).name != args.output_prefix:
        parser.error("--output-prefix must be a filename stem")

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    report_path = out / f"{args.output_prefix}_report.json"
    report = {"status": "STARTING", "model_id": args.model_id,
              "revision": args.revision, "tp": args.tp,
              "sequence_lengths": list(seq_lengths),
              "cache_prefix": args.cache_prefix,
              "decode_steps": args.decode_steps,
              "_report_path": str(report_path)}

    try:
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer

        dest = snapshot_download(
            args.model_id, revision=args.revision, local_dir=args.local_dir,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])
        cfg_raw = json.loads((Path(dest) / "config.json").read_text(encoding="utf8"))
        cfg = load_text_config(cfg_raw, model_id=args.model_id,
                               revision=args.revision)
        if cfg.model_id != args.model_id or cfg.revision != args.revision:
            raise ValueError("loaded config identity mismatch")

        tokenizer = None
        if args.ref_report is None:
            tokenizer = AutoTokenizer.from_pretrained(dest)
        seqs, gens = load_ids(args.ref_report, args.text_cases, tokenizer,
                              seq_lengths, args.model_id, args.revision)
        report["sequences"] = {
            key: {"input_ids": list(ids), "sha256": sha256_ids(ids)}
            for key, ids in seqs.items()}
        report["generation_prompts"] = gens
        eos_ids = set(cfg.eos_token_ids)
        if not eos_ids:
            raise ValueError("no EOS ids")
        fsync_write_json(report_path, report)

        devices = np.asarray(jax.devices())
        if devices.size < args.tp:
            raise ValueError(f"requested tp={args.tp}, found {devices.size} devices")
        selected_devices = devices[:args.tp]
        mesh = Mesh(selected_devices.reshape(1, args.tp), ("data", "tp"))
        load_started = time.monotonic()
        flat, peak_rss = LOADER.stream_load(
            dest, str(Path(dest) / "model.safetensors.index.json"), mesh,
            kv_heads=cfg.num_key_value_heads, tp=args.tp)
        params = PACK.pack_params(flat, cfg)
        del flat
        geometry = MODEL.make_G(cfg, CHUNK=64)
        report["load"] = {
            "seconds": time.monotonic() - load_started,
            "host_rss_peak_gb": peak_rss,
            "text_tensor_count": int(cfg.expected_text_tensor_count()),
            "hbm_after_load": hbm_snapshot()}
        fsync_write_json(report_path, report)
        print("TPU_LOADED", flush=True)

        logits = {}
        for mode in ("fp32", "bf16"):
            _, phase_logits = run_phase(
                params, geometry, mode, seqs, gens, args.max_new_tokens, eos_ids,
                report, seq_lengths, args.cache_prefix, args.decode_steps)
            logits.update(phase_logits)
            report[f"phase_{mode}"]["peak_hbm"] = hbm_snapshot()

        report["phase_bf16"]["drift"] = {
            str(length): metrics(logits[f"logits_{length}"],
                                 logits[f"bf16_{length}"])
            for length in seq_lengths}
        fp32_tokens = [item["generated_ids"]
                       for item in report["phase_fp32"]["generation"]]
        bf16_tokens = [item["generated_ids"]
                       for item in report["phase_bf16"]["generation"]]
        match = sum(a == b for a, b in zip(fp32_tokens, bf16_tokens))
        report["phase_bf16"]["drift"]["token_match"] = f"{match}/{len(fp32_tokens)}"
        report["decode_trace_count"] = max(
            report["phase_fp32"]["trace_count"],
            report["phase_bf16"]["trace_count"])
        report["elapsed_s"] = time.monotonic() - started
        report["status"] = "MEASUREMENTS_COMPLETE"
        fsync_write_json(report_path, report)
        fsync_write_npz(out / f"{args.output_prefix}_logits.npz", **logits)
        print("TPU_DONE", flush=True)
    except Exception as error:
        report.update(status="ERROR", error_type=type(error).__name__,
                      error=str(error))
        fsync_write_json(report_path, report)
        raise


if __name__ == "__main__":
    main()
