"""Complete the missing CPU reference using immutable saved TPU vectors.

No JAX/TPU execution. The reference follows the saved JAX input tokens, so
comparisons after step 0 are teacher-forced, not independent generation parity.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))


def verify_inputs(folder, pin):
    import numpy as np
    previous = json.loads((folder / "report.json").read_text())
    assert previous["model_id"] == pin["model_id"] and previous["revision"] == pin["revision"]
    assert previous["static_cache_validation"] == "PASS"
    assert len(previous["static_steps"]) == 5
    assert [step["trace_count"] for step in previous["static_steps"]] == [1]*5
    rows = dict(previous["measurements"])
    rows.update({f"static_step{x['step']}": x for x in previous["static_steps"]})
    vectors = {}
    compact = folder / "logits.bits.xz"
    if compact.exists():
        import lzma
        import ml_dtypes
        layout = json.loads((folder / "logits-layout.json").read_text())
        raw = lzma.decompress(compact.read_bytes())
        assert hashlib.sha256(raw).hexdigest() == layout["uncompressed_sha256"]
        bits = np.frombuffer(raw, dtype="<u2").reshape(layout["shape"])
        assert len(layout["rows"]) == len(rows) == bits.shape[0]
        for i, entry in enumerate(layout["rows"]):
            name = entry["name"]
            assert entry["source_npz_sha256"] == rows[name]["sha256"]
            assert hashlib.sha256(bits[i].tobytes()).hexdigest() == entry["bits_sha256"]
            vectors[name] = bits[i].view(ml_dtypes.bfloat16).astype(np.float32)
            assert hashlib.sha256(vectors[name].tobytes()).hexdigest() == entry["values_f32_sha256"]
    else:
        for name, row in rows.items():
            path = folder / row["file"]
            assert path.parent == folder and path.suffix == ".npz"
            assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"], name
            with np.load(path, allow_pickle=False) as saved:
                vectors[name] = saved["values_f32"].copy()
    for name, values in vectors.items():
        assert np.isfinite(values).all(), name
    ids = np.load(folder / "input_ids.npy", allow_pickle=False)
    assert hashlib.sha256(ids.tobytes()).hexdigest() == previous["input_sha256"]
    assert ids.shape == (1, 128) and ids.dtype == np.int32
    return previous, ids, vectors


def main(args, report, save):
    import importlib.util
    import numpy as np
    import torch
    import ml_dtypes
    import transformers
    from transformers import DynamicCache
    # Exercise the exact deferred import that failed in TPU version 2 now,
    # before any checkpoint download or real model allocations.
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer
    from huggingface_hub import snapshot_download
    from logit_capture import capture_logits
    from m32_streamed_ref import StreamedQwen35Ref
    from m3_2_ref import mrel_cos
    root = Path(__file__).resolve().parent
    pin = json.loads((root / "checkpoint.json").read_text())
    previous, ids, vectors = verify_inputs(args.input_dir, pin)
    report.update(model_id=pin["model_id"], revision=pin["revision"],
                  source=json.loads((root / "source_manifest.json").read_text()),
                  tpu_source=previous["source"], tpu_report_sha256=hashlib.sha256((args.input_dir / "report.json").read_bytes()).hexdigest(),
                  input_sha256=previous["input_sha256"], accelerator="CPU_ONLY",
                  comparison_mode="cross_run_same_checkpoint_and_ids_teacher_forced_saved_jax_path",
                  environment={"python": sys.version, "executable": sys.executable,
                               "torch": torch.__version__, "transformers": transformers.__version__,
                               "numpy": np.__version__, "torch_threads": 2,
                               "optional_packages_present": {name: importlib.util.find_spec(name) is not None
                                   for name in ("torchvision", "torchaudio", "librosa")}})
    assert sys.prefix != sys.base_prefix, "Reference must run inside the isolated environment"
    assert not any(report["environment"]["optional_packages_present"].values())
    assert torch.__version__ == "2.10.0+cpu" and transformers.__version__ == "5.16.1"
    report["status"] = "INPUTS_AND_IMPORTS_VERIFIED"
    save()
    if args.verify_only:
        return
    torch.set_num_threads(2)
    dest = snapshot_download(pin["model_id"], revision=pin["revision"], local_dir="/tmp/reference_qwen38",
                             max_workers=4, allow_patterns=["*.safetensors", "*.json"])
    index = Path(dest) / "model.safetensors.index.json"
    assert hashlib.sha256(index.read_bytes()).hexdigest() == pin["index_sha256"]
    report["status"] = "WEIGHTS_READY"
    save()
    ref = StreamedQwen35Ref(dest, str(index), verbose=True)
    ref.eval()
    cache = DynamicCache(config=ref.config)
    def capture(name, tensor):
        tensor = tensor.cpu().contiguous()
        values = (tensor.view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
                  if tensor.dtype == torch.bfloat16 else tensor.numpy())
        row = capture_logits(args.output / f"{name}.npz", values)
        report.setdefault("measurements", {})[name] = row
        return tensor.float().numpy()
    def compare(values, reference):
        mrel, cosine = mrel_cos(values, reference)
        return {"mrel": mrel, "cosine": cosine,
                "jax_top1": int(np.argmax(values)), "reference_top1": int(np.argmax(reference))}
    def saved(name):
        return vectors[name]
    with torch.no_grad():
        logits = ref(input_ids=torch.from_numpy(ids.astype(np.int64)), past_key_values=cache, use_cache=True).logits[:, -1:, :]
        prefill_values = capture("reference_prefill", logits)
        report["prefill_metrics"] = compare(saved("jax_prefill"), prefill_values)
        save()
        for step in previous["static_steps"]:
            number, token = step["step"], step["input_token"]
            started = time.monotonic()
            logits = ref(input_ids=torch.tensor([[token]]), past_key_values=cache, use_cache=True).logits
            reference = capture(f"reference_step{number}", logits)
            metrics = compare(saved(f"static_step{number}"), reference)
            report.setdefault("teacher_forced_steps", []).append(
                dict(step=number, input_token=token, elapsed_s=time.monotonic()-started, **metrics))
            if number == 0:
                report["step0_metrics"] = {name: compare(saved(name+"_step0"), reference)
                                           for name in ("frozen", "c2", "static")}
            report["status"] = "REFERENCE_IN_PROGRESS"
            save()
            print("REFERENCE_STEP", number, json.dumps(metrics), flush=True)
    report["status"] = "MEASUREMENTS_COMPLETE"
    save()
    print("REFERENCE_RECOVERY_DONE", json.dumps(report["step0_metrics"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    report = {"started_at_utc": datetime.now(timezone.utc).isoformat(), "status": "STARTING"}
    def save():
        report["elapsed_s"] = time.monotonic()-started
        (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    try:
        main(args, report, save)
    except Exception as error:
        report.update(status="ERROR", error_type=type(error).__name__, error=str(error))
        save()
        raise
