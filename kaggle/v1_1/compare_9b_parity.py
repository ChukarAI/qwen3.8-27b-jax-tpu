"""Fail-closed parity comparator for Qwen3.5-9B (v1.1).

Compares the FP32 layer-streamed reference (run_9b_ref.py) against the TPU
driver (run_9b_tpu.py). Blocking gates:
  * exact model_id/revision match (reports vs pinned constants)
  * exact input_ids match for the 512/1024 sequences and all 6 prompts
  * 512 & 1024 FP32 parity: top-1 match, top-5 5/5, mrel < 1e-3,
    cosine > 0.9999 (recomputed from the logits arrays)
  * 496+16 cache consistency (recomputed): mrel < 1e-3, cosine > 0.9999,
    top-1 match
  * decode_trace_count == 1
  * 6/6 exact greedy token match

Phase-B BF16-vs-FP32 drift is reported as a non-blocking informational table.

Exit 0 only if every blocking gate passes.
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

MODEL_ID = "Qwen/Qwen3.5-9B"
REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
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
    d = np.abs(a - b)
    mrel = float(d.sum() / max(np.abs(b).sum(), 1e-30))
    cos = float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))
    top1 = bool(np.argmax(a) == np.argmax(b))
    ka = np.argpartition(a, -5)[-5:]
    kb = np.argpartition(b, -5)[-5:]
    top5 = len(set(ka.tolist()) & set(kb.tolist())) == 5
    return {"mrel": mrel, "cosine": cos, "max_abs": float(d.max()),
            "top1_match": top1, "top5_match": top5}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref-report", type=Path, required=True)
    parser.add_argument("--ref-logits", type=Path, required=True)
    parser.add_argument("--tpu-report", type=Path, required=True)
    parser.add_argument("--tpu-logits", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    result = {"status": "STARTING",
              "generated_at_utc": datetime.now(timezone.utc).isoformat(),
              "gates": {}, "metrics": {}, "errors": []}
    gate = result["gates"]

    def failif(cond, message):
        if cond:
            result["errors"].append(message)
        return not cond

    try:
        ref = json.loads(args.ref_report.read_text(encoding="utf8"))
        tpu = json.loads(args.tpu_report.read_text(encoding="utf8"))
        ref_npz = np.load(args.ref_logits)
        tpu_npz = np.load(args.tpu_logits)

        gate["reports_complete"] = failif(
            ref.get("status") != "MEASUREMENTS_COMPLETE"
            or tpu.get("status") != "MEASUREMENTS_COMPLETE",
            "a report is not MEASUREMENTS_COMPLETE")
        gate["identity_match"] = failif(
            not (ref.get("model_id") == tpu.get("model_id") == MODEL_ID
                 and ref.get("revision") == tpu.get("revision") == REVISION),
            "model_id/revision mismatch vs pinned constants")

        gate["inputs_match"] = True
        for length in ("512", "1024"):
            r = ref["sequences"][length]
            t = tpu["sequences"][length]
            if not (list(r["input_ids"]) == list(t["input_ids"])
                    and r["sha256"] == t["sha256"]
                    == sha_ids(r["input_ids"])):
                gate["inputs_match"] = False
                result["errors"].append(f"input_ids/sha mismatch for {length}")
        rg = {g["id"]: g for g in ref["generation_prompts"]}
        tg = {g["id"]: g for g in tpu["generation_prompts"]}
        if set(rg) != set(tg) or len(rg) != 6:
            gate["inputs_match"] = False
            result["errors"].append("generation prompt id set mismatch")
        else:
            for k in rg:
                if not (list(rg[k]["input_ids"]) == list(tg[k]["input_ids"])
                        and rg[k]["sha256"] == tg[k]["sha256"]
                        == sha_ids(rg[k]["input_ids"])):
                    gate["inputs_match"] = False
                    result["errors"].append(f"generation prompt ids mismatch: {k}")

        gate["parity_fp32"] = True
        for length in ("512", "1024"):
            m = vector_metrics(tpu_npz[f"logits_{length}"],
                               ref_npz[f"logits_{length}"])
            result["metrics"][length] = m
            ok = (m["top1_match"] and m["top5_match"]
                  and m["mrel"] < MREL_MAX and m["cosine"] > COS_MIN)
            if not ok:
                gate["parity_fp32"] = False
                result["errors"].append(f"FP32 parity gate failed at {length}")

        cache_m = vector_metrics(tpu_npz["cache_final"], tpu_npz["logits_512"])
        result["metrics"]["cache"] = cache_m
        gate["cache_consistency"] = (
            cache_m["top1_match"] and cache_m["mrel"] < MREL_MAX
            and cache_m["cosine"] > COS_MIN)
        if not gate["cache_consistency"]:
            result["errors"].append("496+16 cache consistency gate failed")

        trace = tpu.get("decode_trace_count")
        gate["decode_trace_once"] = trace == 1
        if not gate["decode_trace_once"]:
            result["errors"].append(f"decode_trace_count={trace} != 1")

        ref_tokens = {g["id"]: g["generated_ids"] for g in ref["generation"]}
        tpu_tokens = {g["id"]: g["generated_ids"]
                      for g in tpu["phase_fp32"]["generation"]}
        matched = sum(ref_tokens.get(k) == tpu_tokens.get(k) for k in ref_tokens)
        result["metrics"]["generation_match"] = f"{matched}/{len(ref_tokens)}"
        gate["generation_tokens"] = matched == len(ref_tokens) == 6
        if not gate["generation_tokens"]:
            result["errors"].append(f"greedy token match {matched}/6")

        info = {}
        try:
            for length in ("512", "1024"):
                info[length] = vector_metrics(tpu_npz[f"bf16_{length}"],
                                              tpu_npz[f"logits_{length}"])
            fp32_tok = {g["id"]: g["generated_ids"]
                        for g in tpu["phase_fp32"]["generation"]}
            bf16_tok = {g["id"]: g["generated_ids"]
                        for g in tpu["phase_bf16"]["generation"]}
            info["token_match"] = (f"{sum(fp32_tok.get(k) == bf16_tok.get(k) for k in fp32_tok)}"
                                   f"/{len(fp32_tok)}")
        except Exception as e:
            info["note"] = f"bf16 diagnostics unavailable: {type(e).__name__}"
        result["bf16_diagnostics"] = info

        blocking = [k for k in gate if k != "reports_complete" or True]
        result["accepted"] = all(bool(gate[k]) for k in gate)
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
