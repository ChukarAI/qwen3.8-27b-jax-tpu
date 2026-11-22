"""CPU contract tests for the v1.1 Qwen3.5-9B drivers.

  1. Syntax/import checks for run_9b_ref.py, run_9b_tpu.py, compare_9b_parity.py.
  2. Fail-closed behavior of compare_9b_parity.py on synthetic fixtures
     (clean PASS; ids/revision/top-1/trace mutations FAIL).
  3. Runs test_v1_1_cpu.py end-to-end.

Run:  python test_v1_1_contracts.py
"""
import json
import copy
import py_compile
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TMP = Path(tempfile.gettempdir()) / "v1_1_contracts"
TMP.mkdir(parents=True, exist_ok=True)
V = 16
SCRIPTS = ["run_9b_ref.py", "run_9b_tpu.py", "compare_9b_parity.py"]


def sha_ids(ids):
    import hashlib
    return hashlib.sha256(np.asarray(ids, np.int32).tobytes()).hexdigest()


def build_fixture(root, mutate=None):
    import hashlib
    rng = np.random.RandomState(3)
    ids512 = [i % V for i in range(512)]
    ids1024 = [i % V for i in range(1024)]
    gen_ids = [([1, 2, 3, 4], "en_arithmetic"), ([5, 6], "fa_arithmetic"),
               ([7, 8, 9], "en_sentence"), ([10, 11], "fa_sentence"),
               ([12], "en_follow_instruction"), ([13, 14, 15], "code")]
    ref512 = rng.randn(V).astype(np.float32)
    ref1024 = rng.randn(V).astype(np.float32)
    tpu512 = (ref512 + 1e-7 * rng.randn(V)).astype(np.float32)
    tpu1024 = (ref1024 + 1e-7 * rng.randn(V)).astype(np.float32)
    cache_final = (tpu512 + 1e-7 * rng.randn(V)).astype(np.float32)
    bf512 = (ref512 + 1e-3 * rng.randn(V)).astype(np.float32)
    bf1024 = (ref1024 + 1e-3 * rng.randn(V)).astype(np.float32)
    tokens = [[int(x) for x in np.random.RandomState(i).randint(0, V, 3)]
              for i in range(6)]
    ref = {
        "status": "MEASUREMENTS_COMPLETE",
        "model_id": "Qwen/Qwen3.5-9B",
        "revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        "sequences": {
            "512": {"input_ids": ids512, "sha256": sha_ids(ids512)},
            "1024": {"input_ids": ids1024, "sha256": sha_ids(ids1024)}},
        "generation_prompts": [
            {"id": name, "input_ids": ids, "sha256": sha_ids(ids)}
            for ids, name in gen_ids],
        "generation": [{"id": name, "generated_ids": tokens[i]}
                       for i, (_, name) in enumerate(gen_ids)],
    }
    tpu = {
        "status": "MEASUREMENTS_COMPLETE",
        "model_id": "Qwen/Qwen3.5-9B",
        "revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        "sequences": copy.deepcopy(ref["sequences"]),
        "generation_prompts": copy.deepcopy(ref["generation_prompts"]),
        "phase_fp32": {"generation": [{"id": name, "generated_ids": list(tokens[i])}
                                      for i, (_, name) in enumerate(gen_ids)]},
        "phase_bf16": {"generation": [{"id": name, "generated_ids": list(tokens[i])}
                                      for i, (_, name) in enumerate(gen_ids)]},
        "decode_trace_count": 1,
    }
    npz_ref = {"logits_512": ref512, "logits_1024": ref1024}
    npz_tpu = {"logits_512": tpu512, "logits_1024": tpu1024,
               "cache_final": cache_final, "bf16_512": bf512, "bf16_1024": bf1024}

    if mutate == "ids":
        tpu["sequences"]["512"]["input_ids"] = list(ids512)
        tpu["sequences"]["512"]["input_ids"][0] ^= 1
        tpu["sequences"]["512"]["sha256"] = sha_ids(tpu["sequences"]["512"]["input_ids"])
    elif mutate == "revision":
        tpu["revision"] = "0" * 40
    elif mutate == "top1":
        v = tpu512.copy()
        v[int(np.argmax(v))] -= 10.0  # force a different argmax
        npz_tpu["logits_512"] = v
    elif mutate == "trace":
        tpu["decode_trace_count"] = 2
    elif mutate == "generation":
        tpu["phase_fp32"]["generation"][0]["generated_ids"] = [99, 98, 97]

    root.mkdir(parents=True, exist_ok=True)
    (root / "ref_report.json").write_text(json.dumps(ref), encoding="utf8")
    (root / "tpu_report.json").write_text(json.dumps(tpu), encoding="utf8")
    np.savez(root / "ref_logits.npz", **npz_ref)
    np.savez(root / "tpu_logits.npz", **npz_tpu)
    return root


def run_comparator(root):
    cmd = [sys.executable, str(HERE / "compare_9b_parity.py"),
           "--ref-report", str(root / "ref_report.json"),
           "--ref-logits", str(root / "ref_logits.npz"),
           "--tpu-report", str(root / "tpu_report.json"),
           "--tpu-logits", str(root / "tpu_logits.npz"),
           "--output", str(root / "verdict.json")]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf8")
    verdict = json.loads((root / "verdict.json").read_text(encoding="utf8"))
    return r.returncode, verdict


def main():
    failures = []

    for name in SCRIPTS:
        py_compile.compile(str(HERE / name), doraise=True)
        print(f"COMPILE_OK {name}")

    imp = subprocess.run([sys.executable, "-c",
                          "import run_9b_ref, run_9b_tpu, compare_9b_parity; "
                          "print('IMPORT_OK')"],
                         cwd=str(HERE), capture_output=True, text=True,
                         encoding="utf8")
    if imp.returncode != 0 or "IMPORT_OK" not in imp.stdout:
        failures.append("import check failed: " + imp.stderr[-400:])
    else:
        print("IMPORT_OK all three drivers")

    cases = [("clean", None, 0), ("ids", "ids", 1), ("rev", "revision", 1),
             ("top1", "top1", 1), ("trace", "trace", 1),
             ("gen", "generation", 1)]
    for label, mutation, expected in cases:
        root = build_fixture(TMP / label, mutation)
        rc, verdict = run_comparator(root)
        ok = (rc == expected and verdict["status"] ==
              ("PASS" if expected == 0 else "FAIL"))
        print(f"COMPARATOR_{label.upper()} rc={rc} status={verdict['status']} "
              f"expected_rc={expected} {'OK' if ok else 'FAILED'}")
        if not ok:
            failures.append(f"comparator case {label}")

    cpu = subprocess.run([sys.executable, str(HERE / "test_v1_1_cpu.py")],
                         cwd=str(HERE), capture_output=True, text=True,
                         encoding="utf8")
    tail = [l for l in cpu.stdout.splitlines() if "ALL_V1_1_CPU_TESTS_PASSED" in l]
    print(f"CPU_SUITE rc={cpu.returncode} {'OK' if tail else 'FAILED'}")
    if cpu.returncode != 0 or not tail:
        failures.append("test_v1_1_cpu.py failed: " + cpu.stdout[-800:])

    if failures:
        print("CONTRACT_FAILURES:", failures)
        return 1
    print("ALL_CONTRACT_TESTS_PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
