"""Fail-closed parity comparator for config-driven Qwen3.5/3.8 Dense models.

Compares the FP32 layer-streamed reference against the TPU driver. Blocking
gates cover identity, exact inputs, FP32 logits, cache consistency, one decode
trace, and exact greedy generation. BF16 drift is informational only.
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from run_9b_ref import (
    DEFAULT_MODEL_ID, DEFAULT_REVISION, DEFAULT_SEQ_LENGTHS, parse_seq_lengths)

MREL_MAX = 1e-3
COS_MIN = 0.9999


def sha_ids(ids):
    import hashlib
    return hashlib.sha256(np.asarray(ids, np.int32).tobytes()).hexdigest()


def vector_metrics(a, b):
    a = np.asarray(a, np.float64).reshape(-1)
    b = np.asarray(b, np.float64).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"vector shape mismatch {a.shape} vs {b.shape}")
    delta = np.abs(a - b)
    mrel = float(delta.sum() / max(np.abs(b).sum(), 1e-30))
    cosine = float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))
    top1 = bool(np.argmax(a) == np.argmax(b))
    top5_a = np.argpartition(a, -5)[-5:]
    top5_b = np.argpartition(b, -5)[-5:]
    top5 = len(set(top5_a.tolist()) & set(top5_b.tolist())) == 5
    return {"mrel": mrel, "cosine": cosine, "max_abs": float(delta.max()),
            "top1_match": top1, "top5_match": top5}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--seq-lengths", type=str,
                        default=",".join(map(str, DEFAULT_SEQ_LENGTHS)))
    parser.add_argument("--ref-report", type=Path, required=True)
    parser.add_argument("--ref-logits", type=Path, required=True)
    parser.add_argument("--tpu-report", type=Path, required=True)
    parser.add_argument("--tpu-logits", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        seq_lengths = parse_seq_lengths(args.seq_lengths)
    except ValueError as error:
        parser.error(str(error))

    result = {"status": "STARTING",
              "generated_at_utc": datetime.now(timezone.utc).isoformat(),
              "model_id": args.model_id, "revision": args.revision,
              "sequence_lengths": list(seq_lengths),
              "gates": {}, "metrics": {}, "errors": []}
    gates = result["gates"]

    def failif(condition, message):
        if condition:
            result["errors"].append(message)
        return not condition

    try:
        ref = json.loads(args.ref_report.read_text(encoding="utf8"))
        tpu = json.loads(args.tpu_report.read_text(encoding="utf8"))
        ref_npz = np.load(args.ref_logits)
        tpu_npz = np.load(args.tpu_logits)

        gates["reports_complete"] = failif(
            ref.get("status") != "MEASUREMENTS_COMPLETE"
            or tpu.get("status") != "MEASUREMENTS_COMPLETE",
            "a report is not MEASUREMENTS_COMPLETE")
        gates["identity_match"] = failif(
            not (ref.get("model_id") == tpu.get("model_id") == args.model_id
                 and ref.get("revision") == tpu.get("revision") == args.revision),
            "model_id/revision mismatch vs requested identity")

        gates["inputs_match"] = True
        expected_keys = {str(length) for length in seq_lengths}
        if set(ref.get("sequences", {})) != expected_keys or set(tpu.get("sequences", {})) != expected_keys:
            gates["inputs_match"] = False
            result["errors"].append("sequence key set mismatch")
        for length in seq_lengths:
            key = str(length)
            r = ref["sequences"][key]
            t = tpu["sequences"][key]
            if not (list(r["input_ids"]) == list(t["input_ids"])
                    and r["sha256"] == t["sha256"] == sha_ids(r["input_ids"])):
                gates["inputs_match"] = False
                result["errors"].append(f"input_ids/sha mismatch for {key}")

        ref_gens = {item["id"]: item for item in ref["generation_prompts"]}
        tpu_gens = {item["id"]: item for item in tpu["generation_prompts"]}
        if set(ref_gens) != set(tpu_gens) or len(ref_gens) != 6:
            gates["inputs_match"] = False
            result["errors"].append("generation prompt id set mismatch")
        else:
            for key in ref_gens:
                if not (list(ref_gens[key]["input_ids"]) == list(tpu_gens[key]["input_ids"])
                        and ref_gens[key]["sha256"] == tpu_gens[key]["sha256"]
                        == sha_ids(ref_gens[key]["input_ids"])):
                    gates["inputs_match"] = False
                    result["errors"].append(f"generation prompt ids mismatch: {key}")

        gates["parity_fp32"] = True
        for length in seq_lengths:
            key = str(length)
            measured = vector_metrics(tpu_npz[f"logits_{key}"],
                                      ref_npz[f"logits_{key}"])
            result["metrics"][key] = measured
            if not (measured["top1_match"] and measured["top5_match"]
                    and measured["mrel"] < MREL_MAX
                    and measured["cosine"] > COS_MIN):
                gates["parity_fp32"] = False
                result["errors"].append(f"FP32 parity gate failed at {key}")

        cache_info = tpu.get("phase_fp32", {}).get("cache", {})
        cache_length = int(cache_info.get("sequence_length", seq_lengths[0]))
        cache_key = f"logits_{cache_length}"
        cache_metrics = vector_metrics(tpu_npz["cache_final"], tpu_npz[cache_key])
        result["metrics"]["cache"] = cache_metrics
        gates["cache_consistency"] = (
            cache_metrics["top1_match"] and cache_metrics["mrel"] < MREL_MAX
            and cache_metrics["cosine"] > COS_MIN)
        if cache_info:
            expected_end = int(cache_info["cache_prefix"]) + int(cache_info["decode_steps"])
            if cache_length != expected_end:
                gates["cache_consistency"] = False
                result["errors"].append("cache sequence length != cache-prefix + decode-steps")
        if not gates["cache_consistency"]:
            result["errors"].append("cache consistency gate failed")

        trace = tpu.get("decode_trace_count")
        gates["decode_trace_once"] = trace == 1
        if not gates["decode_trace_once"]:
            result["errors"].append(f"decode_trace_count={trace} != 1")

        ref_tokens = {item["id"]: item["generated_ids"] for item in ref["generation"]}
        tpu_tokens = {item["id"]: item["generated_ids"]
                      for item in tpu["phase_fp32"]["generation"]}
        matched = sum(ref_tokens.get(key) == tpu_tokens.get(key) for key in ref_tokens)
        result["metrics"]["generation_match"] = f"{matched}/{len(ref_tokens)}"
        gates["generation_tokens"] = matched == len(ref_tokens) == 6
        if not gates["generation_tokens"]:
            result["errors"].append(f"greedy token match {matched}/6")

        diagnostics = {}
        try:
            for length in seq_lengths:
                key = str(length)
                diagnostics[key] = vector_metrics(tpu_npz[f"bf16_{key}"],
                                                  tpu_npz[f"logits_{key}"])
            fp32_tokens = {item["id"]: item["generated_ids"]
                           for item in tpu["phase_fp32"]["generation"]}
            bf16_tokens = {item["id"]: item["generated_ids"]
                           for item in tpu["phase_bf16"]["generation"]}
            diagnostics["token_match"] = (
                f"{sum(fp32_tokens.get(key) == bf16_tokens.get(key) for key in fp32_tokens)}"
                f"/{len(fp32_tokens)}")
        except Exception as error:
            diagnostics["note"] = f"bf16 diagnostics unavailable: {type(error).__name__}"
        result["bf16_diagnostics"] = diagnostics

        result["accepted"] = all(bool(value) for value in gates.values())
        result["status"] = "PASS" if result["accepted"] else "FAIL"
    except Exception as error:
        result["status"] = "FAIL"
        result["accepted"] = False
        result["error_type"] = type(error).__name__
        result["error"] = str(error)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result.get("accepted") else 1


if __name__ == "__main__":
    sys.exit(main())
