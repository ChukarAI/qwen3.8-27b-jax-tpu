"""CPU contract tests for the config-driven v1.1 Dense drivers.

Checks driver imports, fail-closed comparator behavior on synthetic fixtures,
and runs the numerical CPU suite end-to-end.
"""
import copy
import json
import py_compile
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from run_9b_ref import DEFAULT_MODEL_ID, DEFAULT_REVISION

HERE = Path(__file__).resolve().parent
TMP = Path(tempfile.gettempdir()) / "v1_1_contracts"
TMP.mkdir(parents=True, exist_ok=True)
V = 16
SCRIPTS = ["run_9b_ref.py", "run_9b_tpu.py", "compare_9b_parity.py"]
WRAPPERS = ["run_tpu.py", "run_ref.py", "compare_parity.py"]


def sha_ids(ids):
    import hashlib
    return hashlib.sha256(np.asarray(ids, np.int32).tobytes()).hexdigest()


def build_fixture(root, mutate=None, model_id=DEFAULT_MODEL_ID,
                  revision=DEFAULT_REVISION, lengths=(512, 1024)):
    rng = np.random.RandomState(3)
    sequence_ids = {str(length): [index % V for index in range(length)]
                    for length in lengths}
    gen_ids = [([1, 2, 3, 4], "en_arithmetic"), ([5, 6], "fa_arithmetic"),
               ([7, 8, 9], "en_sentence"), ([10, 11], "fa_sentence"),
               ([12], "en_follow_instruction"), ([13, 14, 15], "code")]
    ref_vectors = {key: rng.randn(V).astype(np.float32)
                   for key in sequence_ids}
    tpu_vectors = {key: (value + 1e-7 * rng.randn(V)).astype(np.float32)
                   for key, value in ref_vectors.items()}
    first_key = str(lengths[0])
    cache_final = (tpu_vectors[first_key] + 1e-7 * rng.randn(V)).astype(np.float32)
    bf16_vectors = {key: (value + 1e-3 * rng.randn(V)).astype(np.float32)
                    for key, value in ref_vectors.items()}
    tokens = [[int(value) for value in np.random.RandomState(index).randint(0, V, 3)]
              for index in range(6)]
    ref = {
        "status": "MEASUREMENTS_COMPLETE",
        "model_id": model_id,
        "revision": revision,
        "sequences": {
            key: {"input_ids": ids, "sha256": sha_ids(ids)}
            for key, ids in sequence_ids.items()},
        "generation_prompts": [
            {"id": name, "input_ids": ids, "sha256": sha_ids(ids)}
            for ids, name in gen_ids],
        "generation": [{"id": name, "generated_ids": tokens[index]}
                       for index, (_, name) in enumerate(gen_ids)],
    }
    tpu = {
        "status": "MEASUREMENTS_COMPLETE",
        "model_id": model_id,
        "revision": revision,
        "sequences": copy.deepcopy(ref["sequences"]),
        "generation_prompts": copy.deepcopy(ref["generation_prompts"]),
        "phase_fp32": {
            "cache": {"sequence_length": lengths[0],
                      "cache_prefix": lengths[0] - 1, "decode_steps": 1},
            "generation": [{"id": name, "generated_ids": list(tokens[index])}
                           for index, (_, name) in enumerate(gen_ids)]},
        "phase_bf16": {
            "generation": [{"id": name, "generated_ids": list(tokens[index])}
                           for index, (_, name) in enumerate(gen_ids)]},
        "decode_trace_count": 1,
    }
    ref_npz = {f"logits_{key}": value for key, value in ref_vectors.items()}
    tpu_npz = {f"logits_{key}": value for key, value in tpu_vectors.items()}
    tpu_npz["cache_final"] = cache_final
    tpu_npz.update({f"bf16_{key}": value for key, value in bf16_vectors.items()})

    if mutate == "ids":
        tpu["sequences"][first_key]["input_ids"] = list(sequence_ids[first_key])
        tpu["sequences"][first_key]["input_ids"][0] ^= 1
        tpu["sequences"][first_key]["sha256"] = sha_ids(
            tpu["sequences"][first_key]["input_ids"])
    elif mutate == "revision":
        tpu["revision"] = "0" * 40
    elif mutate == "identity":
        tpu["model_id"] = "Qwen/not-the-requested-model"
    elif mutate == "top1":
        values = tpu_vectors[first_key].copy()
        values[int(np.argmax(values))] -= 10.0
        tpu_npz[f"logits_{first_key}"] = values
    elif mutate == "trace":
        tpu["decode_trace_count"] = 2
    elif mutate == "generation":
        tpu["phase_fp32"]["generation"][0]["generated_ids"] = [99, 98, 97]

    root.mkdir(parents=True, exist_ok=True)
    (root / "ref_report.json").write_text(json.dumps(ref), encoding="utf8")
    (root / "tpu_report.json").write_text(json.dumps(tpu), encoding="utf8")
    np.savez(root / "ref_logits.npz", **ref_npz)
    np.savez(root / "tpu_logits.npz", **tpu_npz)
    return root


def run_comparator(root, model_id=DEFAULT_MODEL_ID, revision=DEFAULT_REVISION,
                   lengths=(512, 1024)):
    command = [sys.executable, str(HERE / "compare_9b_parity.py"),
               "--model-id", model_id, "--revision", revision,
               "--seq-lengths", ",".join(map(str, lengths)),
               "--ref-report", str(root / "ref_report.json"),
               "--ref-logits", str(root / "ref_logits.npz"),
               "--tpu-report", str(root / "tpu_report.json"),
               "--tpu-logits", str(root / "tpu_logits.npz"),
               "--output", str(root / "verdict.json")]
    completed = subprocess.run(command, capture_output=True, text=True, encoding="utf8")
    verdict = json.loads((root / "verdict.json").read_text(encoding="utf8"))
    return completed.returncode, verdict


def main():
    failures = []

    for name in SCRIPTS + WRAPPERS:
        py_compile.compile(str(HERE / name), doraise=True)
        print(f"COMPILE_OK {name}")

    imported = subprocess.run(
        [sys.executable, "-c",
         "import run_9b_ref, run_9b_tpu, compare_9b_parity; print('IMPORT_OK')"],
        cwd=str(HERE), capture_output=True, text=True, encoding="utf8")
    if imported.returncode != 0 or "IMPORT_OK" not in imported.stdout:
        failures.append("import check failed: " + imported.stderr[-400:])
    else:
        print("IMPORT_OK all three drivers")

    repo_root = HERE.parent.parent
    for name in WRAPPERS:
        wrapper = subprocess.run(
            [sys.executable, "-B", str(HERE / name), "--help"],
            cwd=str(repo_root), capture_output=True, text=True, encoding="utf8")
        ok = wrapper.returncode == 0 and "usage:" in wrapper.stdout
        print(f"WRAPPER_HELP {name} rc={wrapper.returncode} "
              f"{'OK' if ok else 'FAILED'}")
        if not ok:
            failures.append(
                f"wrapper help {name}: " + wrapper.stderr[-400:])

    cases = [("clean", None, 0), ("ids", "ids", 1), ("rev", "revision", 1),
             ("identity", "identity", 1), ("top1", "top1", 1),
             ("trace", "trace", 1), ("gen", "generation", 1)]
    for label, mutation, expected in cases:
        root = build_fixture(TMP / label, mutation)
        returncode, verdict = run_comparator(root)
        ok = (returncode == expected and verdict["status"] ==
              ("PASS" if expected == 0 else "FAIL"))
        print(f"COMPARATOR_{label.upper()} rc={returncode} status={verdict['status']} "
              f"expected_rc={expected} {'OK' if ok else 'FAILED'}")
        if not ok:
            failures.append(f"comparator case {label}")

    model4b = "Qwen/Qwen3.5-4B"
    revision4b = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
    root4b = build_fixture(TMP / "4b_clean", model_id=model4b,
                           revision=revision4b, lengths=(128, 256))
    returncode, verdict = run_comparator(root4b, model_id=model4b,
                                         revision=revision4b, lengths=(128, 256))
    ok = returncode == 0 and verdict["status"] == "PASS"
    print(f"COMPARATOR_4B_CONFIGURABLE rc={returncode} status={verdict['status']} "
          f"{'OK' if ok else 'FAILED'}")
    if not ok:
        failures.append("comparator 4B configurable case")

    invalid = subprocess.run(
        [sys.executable, str(HERE / "run_9b_tpu.py"),
         "--output", str(TMP / "invalid_cache"),
         "--seq-lengths", "128,256", "--cache-prefix", "100",
         "--decode-steps", "16"],
        capture_output=True, text=True, encoding="utf8")
    ok = (invalid.returncode == 2
          and "first sequence length must equal" in invalid.stderr)
    print(f"TPU_CACHE_CONTRACT rc={invalid.returncode} {'OK' if ok else 'FAILED'}")
    if not ok:
        failures.append("TPU cache contract")

    cpu = subprocess.run([sys.executable, str(HERE / "test_v1_1_cpu.py")],
                         cwd=str(HERE), capture_output=True, text=True,
                         encoding="utf8")
    tail = [line for line in cpu.stdout.splitlines()
            if "ALL_V1_1_CPU_TESTS_PASSED" in line]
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
