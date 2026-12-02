"""CPU verification suite for the v1.1 config-driven engine (no TPU, no weights).

Covers:
  1. Real metadata parsing + TP=8 sharding plan for 27B and 9B.
  2. Local transformers AutoConfig compatibility with 9B's config.json.
  3. Exact v1.0 vs v1.1 FP32 equivalence on synthetic tiny weights
     (prefill logits, decode logits, prefill+decode cache consistency).
  4. 9B-proportioned tiny hybrid model in fp32 and bf16, tie_word_embeddings
     pack_params paths, and bf16-vs-fp32 drift.
  5. 4B metadata, reference tied-embedding loading, configurable sequences,
     and tied-embedding execution on a simulated eight-device CPU mesh.
  6. Stored tensor counts for 0.8B/2B/4B/9B/27B, mixed BF16/FP32 loading,
     and unindexed single-shard fallback.
  7. Untied and tied lm_head sharding on a simulated eight-device CPU mesh.
  8. Full cached-prefill, multi-step decode, and run_phase generation for
     non-divisible KV heads on TP=8, plus TP=1 sanity.

Run:  python test_v1_1_cpu.py
"""
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
LATEST = HERE.parent / "latest"
TMP = Path(tempfile.gettempdir()) / "v1_1_cpu_test"
CONFIGS = TMP / "configs"
TMP.mkdir(parents=True, exist_ok=True)
CONFIGS.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE))

REPORT = []


def log(msg):
    print(msg, flush=True)
    REPORT.append(msg)


def ensure_config(model_id, revision, fname):
    path = CONFIGS / fname
    if path.exists():
        return path
    import requests
    url = f"https://huggingface.co/{model_id}/resolve/{revision}/config.json"
    r = requests.get(url, timeout=40)
    r.raise_for_status()
    assert len(r.content) < 10_000, "config larger than 10 KB"
    path.write_bytes(r.content)
    return path


def tiny_spec():
    return dict(HID=64, I=128, VOCAB=64, N=4, CHUNK=4, S=8,
                H_K=2, H_V=4, DK=8, DV=8, Q_H=4, KV_H=2, HD=16, RD=8,
                CONV_K=4)


def tiny_config_dict(spec, q_heads, kv_heads, tie=False):
    layers = ["linear_attention"] * (spec["N"] - 1) + ["full_attention"]
    return {"text_config": {
        "num_hidden_layers": spec["N"], "layer_types": layers,
        "full_attention_interval": 4,
        "hidden_size": spec["HID"], "intermediate_size": spec["I"],
        "vocab_size": spec["VOCAB"], "max_position_embeddings": 4096,
        "rms_norm_eps": 1e-6,
        "num_attention_heads": q_heads, "num_key_value_heads": kv_heads,
        "head_dim": spec["HD"],
        "rope_parameters": {"partial_rotary_factor": spec["RD"] / spec["HD"],
                            "rope_theta": 1e7},
        "attention_bias": False, "attn_output_gate": True,
        "linear_num_key_heads": spec["H_K"],
        "linear_num_value_heads": spec["H_V"],
        "linear_key_head_dim": spec["DK"],
        "linear_value_head_dim": spec["DV"],
        "linear_conv_kernel_dim": spec["CONV_K"],
        "eos_token_id": 1,
    }, "tie_word_embeddings": tie}


def build_flat_weights(spec, q_heads, kv_heads, tie=False, seed=0):
    rng = np.random.RandomState(seed)
    f32 = lambda *s: (rng.randn(*s) * 0.02).astype(np.float32)
    flat = {
        "embed": f32(spec["VOCAB"], spec["HID"]),
        "final_norm": f32(spec["HID"]),
    }
    if not tie:
        flat["lm_head"] = f32(spec["HID"], spec["VOCAB"])
    H, I, V = spec["HID"], spec["I"], spec["VOCAB"]
    HK, HV, DK, DV = spec["H_K"], spec["H_V"], spec["DK"], spec["DV"]
    QH, KVH, HD = q_heads, kv_heads, spec["HD"]
    C = 2 * HK * DK + HV * DV
    for i in range(spec["N"]):
        full = (i + 1) % 4 == 0
        L = {
            "input_layernorm.weight": f32(H),
            "post_attention_layernorm.weight": f32(H),
            "mlp.gate_proj.weight": f32(I, H),
            "mlp.up_proj.weight": f32(I, H),
            "mlp.down_proj.weight": f32(H, I),
        }
        if full:
            L.update({
                "self_attn.q_proj.weight": f32(QH * HD * 2, H),
                "self_attn.k_proj.weight": f32(KVH * HD, H),
                "self_attn.v_proj.weight": f32(KVH * HD, H),
                "self_attn.o_proj.weight": f32(H, QH * HD),
                "self_attn.q_norm.weight": f32(HD),
                "self_attn.k_norm.weight": f32(HD),
            })
        else:
            L.update({
                "linear_attn.in_proj_qkv.weight": f32(C, H),
                "linear_attn.in_proj_z.weight": f32(HV * DV, H),
                "linear_attn.in_proj_b.weight": f32(HV, H),
                "linear_attn.in_proj_a.weight": f32(HV, H),
                "linear_attn.conv1d.weight": f32(C, 1, spec["CONV_K"]),
                "linear_attn.dt_bias": f32(HV),
                "linear_attn.A_log": f32(HV),
                "linear_attn.norm.weight": f32(DV),
                "linear_attn.out_proj.weight": f32(H, HV * DV),
            })
        for k, v in L.items():
            flat[f"L{i}.{k}"] = v
    return flat


RUNNER = r'''
import json, sys
import numpy as np
import jax, jax.numpy as jnp
sys.path.insert(0, sys.argv[1])
version = sys.argv[2]
flat_npz = np.load(sys.argv[3])
spec = json.loads(sys.argv[4])
out_path = sys.argv[5]

import qwen38_model as M
import qwen38_generation as GEN
import qwen38_decode as DEC

params = {"layers": {i: {} for i in range(spec["N"])}}
for key in flat_npz.files:
    arr = jnp.asarray(flat_npz[key])
    if key.startswith("L"):
        li, attr = key[1:].split(".", 1)
        params["layers"][int(li)][attr] = arr
    else:
        params[key] = arr

cfg_dict = spec["cfg"]
if version == "v10":
    G = M.make_model_cfg(
        HID=spec["HID"], H_K=spec["H_K"], H_V=spec["H_V"], D_K=spec["DK"],
        D_V=spec["DV"], Q_H=spec["Q_H"], KV_H=spec["KV_H"], HD=spec["HD"],
        RD=spec["RD"], VOCAB=spec["VOCAB"], N_LAYERS=spec["N"], I=spec["I"],
        CHUNK=spec["CHUNK"], full_interval=4)
    kw = {"compute_dtype": jnp.float32}
else:
    from qwen_config import load_text_config
    cfg = load_text_config(cfg_dict)
    G = M.make_G(cfg, CHUNK=spec["CHUNK"])
    kw = {"act_dtype": "fp32"}

rng = np.random.RandomState(7)
ids = jnp.asarray(rng.randint(0, spec["VOCAB"], (1, spec["S"])), jnp.int32)
nxt = jnp.asarray([[5]], jnp.int32)
ids_ext = jnp.concatenate([ids, nxt], axis=1)
cap = spec["S"] + 4

with jax.default_matmul_precision("highest"):
    prefill_all = M.prefill_logits(params, ids, G)
    prefill_last, cache = GEN.prefill_with_cache(params, ids, G, cache_capacity=cap, **kw)
    decode_logits, _ = DEC.decode_step(params, nxt, jnp.asarray(spec["S"], jnp.int32), cache, G, **kw)
    full_last, _ = GEN.prefill_with_cache(params, ids_ext, G, cache_capacity=cap + 1, **kw)

np.savez(out_path,
         prefill_all=np.asarray(prefill_all),
         prefill_last=np.asarray(prefill_last),
         decode_logits=np.asarray(decode_logits),
         full_last=np.asarray(full_last))
print("RUNNER_OK", version)
'''


def run_runner(version, rundir, flat, spec, out):
    weights = TMP / f"weights_{version}.npz"
    np.savez(weights, **flat)
    env_spec = dict(spec)
    env_spec["cfg"] = tiny_config_dict(spec, spec["Q_H"], spec["KV_H"])
    r = subprocess.run(
        [sys.executable, "-c", RUNNER, str(rundir), version, str(weights),
         json.dumps(env_spec), str(out)],
        capture_output=True, text=True, encoding="utf8")
    if r.returncode != 0:
        print(r.stdout)
        print(r.stderr)
        raise RuntimeError(f"runner {version} failed rc={r.returncode}")
    return np.load(out)


def max_abs(a, b):
    return float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))


TP8_RUNNER = r'''
import json, sys
import numpy as np
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
sys.path.insert(0, sys.argv[1])
flat_npz = np.load(sys.argv[2])
spec = json.loads(sys.argv[3])
out_path = sys.argv[4]

import m3_1_kaggle as PACK
import m3_1_loader as LOADER
import qwen38_decode as DEC
import qwen38_generation as GEN
import qwen38_model as MODEL
import run_9b_tpu as DRIVER
from qwen_config import load_text_config

tp = spec["TP"]
assert len(jax.devices()) == tp, len(jax.devices())
cfg = load_text_config(spec["cfg"])
G = MODEL.make_G(cfg, CHUNK=spec["CHUNK"])
mesh = Mesh(np.asarray(jax.devices()).reshape(1, tp), ("data", "tp"))
flat = {}
for key in flat_npz.files:
    if key == "embed":
        name = "model.language_model.embed_tokens.weight"
    elif key == "final_norm":
        name = "model.language_model.norm.weight"
    elif key.startswith("L"):
        li, attr = key[1:].split(".", 1)
        name = f"model.language_model.layers.{li}.{attr}"
    elif key == "lm_head":
        name = "lm_head.weight"
    else:
        raise AssertionError(key)
    array = flat_npz[key]
    if LOADER._needs_transpose_for_consumer(name, array.shape):
        array = np.ascontiguousarray(array.T)
    flat[name] = array

sharded = {}
with mesh:
    for name, array in flat.items():
        sharding = LOADER._sharding_for(
            name, array.shape, mesh, kv_heads=cfg.num_key_value_heads, tp=tp)
        sharded[name] = jax.device_put(jnp.asarray(array), sharding)
    params = PACK.pack_params(sharded, cfg, verbose=False)

embed_spec = NamedSharding(mesh, P("tp", None))
head_spec = NamedSharding(mesh, P(None, "tp"))
replicated_spec = NamedSharding(mesh, P())
assert params["embed"].sharding == embed_spec
assert params["lm_head"].sharding == head_spec
if cfg.tie_word_embeddings:
    assert "lm_head.weight" not in flat
    assert np.array_equal(np.asarray(params["lm_head"]),
                          np.transpose(np.asarray(params["embed"]), (1, 0)))
else:
    assert np.array_equal(np.asarray(params["lm_head"]),
                          np.transpose(flat_npz["lm_head"]))
full_layer = params["layers"][spec["N"] - 1]
kv_replicated = cfg.num_key_value_heads % tp != 0
if kv_replicated:
    assert full_layer["self_attn.k_proj.weight"].sharding == replicated_spec
    assert full_layer["self_attn.v_proj.weight"].sharding == replicated_spec
else:
    kv_spec = NamedSharding(mesh, P("tp", None))
    assert full_layer["self_attn.k_proj.weight"].sharding == kv_spec
    assert full_layer["self_attn.v_proj.weight"].sharding == kv_spec

rng = np.random.RandomState(17)
ids = jnp.asarray(rng.randint(0, spec["VOCAB"], (1, spec["S"])), jnp.int32)
nxt = jnp.asarray([[5]], jnp.int32)
cap = spec["S"] + 4
report = {
    "devices": len(jax.devices()),
    "tp": tp,
    "embed_shape": list(params["embed"].shape),
    "lm_head_shape": list(params["lm_head"].shape),
    "embed_shards": len(params["embed"].addressable_shards),
    "lm_head_shards": len(params["lm_head"].addressable_shards),
    "tied": cfg.tie_word_embeddings,
    "kv_replicated": kv_replicated,
    "kv_shards": len(full_layer["self_attn.k_proj.weight"].addressable_shards),
    "cache_consistency": {},
    "cache_mrel": {},
}
for mode in ("fp32", "bf16"):
    prefill = jax.jit(lambda p, x: GEN.prefill_with_cache(
        p, x, G, cache_capacity=cap + 3, act_dtype=mode))
    decode = jax.jit(lambda p, t, pos, cache: DEC.decode_step(
        p, t, pos, cache, G, act_dtype=mode))
    full = jax.jit(lambda p, x: GEN.prefill_with_cache(
        p, x, G, cache_capacity=cap + 3, act_dtype=mode))
    last, cache = prefill(params, ids)
    extended_ids = ids
    decoded = None
    first_consistency = None
    first_mrel = None
    for step in range(3):
        token = nxt if step == 0 else jnp.asarray([[5 + step]], jnp.int32)
        decoded, cache = decode(
            params, token, jnp.asarray(spec["S"] + step, jnp.int32), cache)
        extended_ids = jnp.concatenate([extended_ids, token], axis=1)
        if step in (0, 2):
            full_last, _ = full(params, extended_ids)
            delta = np.abs(np.asarray(decoded, np.float64)
                           - np.asarray(full_last[:, -1:, :], np.float64))
            current = float(delta.max())
            current_mrel = float(delta.sum()
                                 / max(np.abs(np.asarray(
                                     full_last[:, -1:, :], np.float64)).sum(), 1e-30))
            if step == 0:
                first_consistency = current
                first_mrel = current_mrel
            else:
                consistency = current
                mrel = current_mrel
    jax.block_until_ready((last, decoded, full_last))
    assert bool(jnp.isfinite(last).all())
    assert bool(jnp.isfinite(decoded).all())
    first_limit = 1e-4 if mode == "fp32" else 5e-3
    final_limit = 1e-4 if mode == "fp32" else 5e-3
    assert first_mrel < first_limit, (mode, "first_mrel", first_mrel)
    assert mrel < final_limit, (mode, "final_mrel", mrel)
    assert first_consistency < 1e-3
    assert consistency < 1e-3
    report["cache_consistency"][mode] = consistency
    report["cache_mrel"][mode] = mrel
    report.setdefault("first_step_consistency", {})[mode] = first_consistency
    report.setdefault("first_step_mrel", {})[mode] = first_mrel

seq_lengths = [spec["S"], spec["S"] + 4]
cache_prefix = spec["S"] - 2
decode_steps = 2
phase_report = {
    "_report_path": str(out_path) + ".run_phase.json",
    "phase_fp32": {},
}
rng = np.random.RandomState(23)
seqs = {str(length): rng.randint(0, spec["VOCAB"], length).tolist()
        for length in seq_lengths}
gens = [{"id": "repro", "input_ids": [1, 2, 3], "sha256": "unused"}]
DRIVER.run_phase(
    params, G, "fp32", seqs, gens, 3, {1}, phase_report,
    seq_lengths, cache_prefix, decode_steps)
assert phase_report["phase_fp32"]["trace_count"] == 1
assert len(phase_report["phase_fp32"]["generation"]) == 1
assert phase_report["phase_fp32"]["generation"][0]["generated_ids"]
report["run_phase_trace_count"] = phase_report["phase_fp32"]["trace_count"]
report["run_phase_generated_tokens"] = len(
    phase_report["phase_fp32"]["generation"][0]["generated_ids"])

with open(out_path, "w", encoding="utf8") as handle:
    json.dump(report, handle, indent=2)
print("TP8_RUNNER_OK")
'''


def check_fp32_prefill_precision():
    import jax
    import jax.numpy as jnp
    import qwen38_model as MODEL
    from qwen_config import load_text_config

    spec = tiny_spec()
    flat = build_flat_weights(spec, 4, 2)
    params = {"layers": {i: {} for i in range(spec["N"])}}
    for key, value in flat.items():
        if key.startswith("L"):
            li, attr = key[1:].split(".", 1)
            params["layers"][int(li)][attr] = jnp.asarray(value)
        else:
            params[key] = jnp.asarray(value)
    cfg = load_text_config(tiny_config_dict(spec, 4, 2))
    geometry = MODEL.make_G(cfg, CHUNK=spec["CHUNK"])
    ids = jnp.asarray([[1, 2, 3, 4, 5, 6, 7, 8]], jnp.int32)
    with jax.default_matmul_precision("bfloat16"):
        jaxpr = jax.make_jaxpr(
            lambda p, x: MODEL.prefill_hidden(
                p, x, geometry, act_dtype="fp32"))(params, ids)
    precisions = [eq.params.get("precision") for eq in jaxpr.jaxpr.eqns
                  if eq.primitive.name == "dot_general"]
    assert precisions
    assert all(all(item == jax.lax.Precision.HIGHEST for item in pair)
               for pair in precisions)
    log("FP32_PREFILL_HIGHEST_OK")


E2E_RUNNER = r'''
import hashlib
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

HERE = Path(sys.argv[1])
sys.path.insert(0, str(HERE))

import m3_1_kaggle as PACK
import m3_1_loader as LOADER
import qwen38_model as MODEL
import run_9b_tpu as DRIVER
from qwen_config import load_text_config
from run_9b_ref import DEFAULT_MODEL_ID, DEFAULT_REVISION

spec = json.loads(sys.argv[3])
out_root = Path(sys.argv[4])
assert len(jax.devices()) == 8
cfg = load_text_config(spec["cfg"])
G = MODEL.make_G(cfg, CHUNK=spec["CHUNK"])
mesh = Mesh(np.asarray(jax.devices()).reshape(1, 8), ("data", "tp"))
flat_npz = np.load(sys.argv[2])
flat = {}
for key in flat_npz.files:
    if key == "embed":
        name = "model.language_model.embed_tokens.weight"
    elif key == "final_norm":
        name = "model.language_model.norm.weight"
    elif key.startswith("L"):
        li, attr = key[1:].split(".", 1)
        name = f"model.language_model.layers.{li}.{attr}"
    elif key == "lm_head":
        name = "lm_head.weight"
    else:
        raise AssertionError(key)
    array = flat_npz[key]
    if LOADER._needs_transpose_for_consumer(name, array.shape):
        array = np.ascontiguousarray(array.T)
    flat[name] = array

with jax.set_mesh(mesh):
    sharded = {}
    for name, array in flat.items():
        sharding = LOADER._sharding_for(
            name, array.shape, mesh, kv_heads=cfg.num_key_value_heads, tp=8)
        sharded[name] = jax.device_put(jnp.asarray(array), sharding)
    params = PACK.pack_params(sharded, cfg, verbose=False)

    ref_dir = out_root / "ref"
    tpu_dir = out_root / "tpu"
    ref_dir.mkdir(parents=True, exist_ok=True)
    tpu_dir.mkdir(parents=True, exist_ok=True)
    seq_lengths = [spec["S"], spec["S"] + 4]
    cache_prefix = spec["S"] - 2
    decode_steps = 2
    max_new = 3
    eos_ids = {1}
    rng = np.random.RandomState(31)
    seqs = {str(length): rng.randint(0, spec["VOCAB"], length).tolist()
            for length in seq_lengths}
    prompt_ids = [[1], [2, 3], [4, 5, 6], [7, 8], [9, 10], [11, 12, 13]]
    prompt_names = ["p0", "p1", "p2", "p3", "p4", "p5"]
    gens = [{"id": name, "input_ids": ids,
             "sha256": DRIVER.sha256_ids(ids)}
            for name, ids in zip(prompt_names, prompt_ids)]
    sequences = {key: {"input_ids": ids, "sha256": DRIVER.sha256_ids(ids)}
                 for key, ids in seqs.items()}

    ref_prefill = jax.jit(lambda p, x: MODEL.prefill_logits(
        p, x, G, act_dtype="fp32"))
    ref_logits = {}
    for length in seq_lengths:
        ids = jnp.asarray(np.asarray(seqs[str(length)], np.int32)[None, :])
        vec = np.asarray(ref_prefill(params, ids)[0, -1], np.float32)
        ref_logits[f"logits_{length}"] = vec

    ref_generation = []
    for item in gens:
        ids = list(item["input_ids"])
        generated = []
        for _ in range(max_new):
            vec = np.asarray(ref_prefill(
                params, jnp.asarray(np.asarray(ids, np.int32)[None, :]))[0, -1])
            token = int(np.argmax(vec))
            generated.append(token)
            ids.append(token)
            if token in eos_ids:
                break
        ref_generation.append({"id": item["id"], "generated_ids": generated})

    ref_report = {
        "status": "MEASUREMENTS_COMPLETE",
        "model_id": DEFAULT_MODEL_ID,
        "revision": DEFAULT_REVISION,
        "sequences": sequences,
        "generation_prompts": gens,
        "generation": ref_generation,
    }
    DRIVER.fsync_write_json(ref_dir / "ref_9b_report.json", ref_report)
    DRIVER.fsync_write_npz(ref_dir / "ref_9b_logits.npz", **ref_logits)

    tpu_report = {
        "status": "STARTING",
        "model_id": DEFAULT_MODEL_ID,
        "revision": DEFAULT_REVISION,
        "tp": 8,
        "sequence_lengths": seq_lengths,
        "cache_prefix": cache_prefix,
        "decode_steps": decode_steps,
        "sequences": sequences,
        "generation_prompts": gens,
        "_report_path": str(tpu_dir / "tpu_9b_report.json"),
        "phase_fp32": {},
        "phase_bf16": {},
    }
    tpu_logits = {}
    for mode in ("fp32", "bf16"):
        _, phase_logits = DRIVER.run_phase(
            params, G, mode, seqs, gens, max_new, eos_ids, tpu_report,
            seq_lengths, cache_prefix, decode_steps)
        tpu_logits.update(phase_logits)
        tpu_report[f"phase_{mode}"]["peak_hbm"] = []

    tpu_report["phase_bf16"]["drift"] = {
        str(length): DRIVER.metrics(tpu_logits[f"logits_{length}"],
                                    tpu_logits[f"bf16_{length}"])
        for length in seq_lengths}
    fp32_tokens = [item["generated_ids"]
                   for item in tpu_report["phase_fp32"]["generation"]]
    bf16_tokens = [item["generated_ids"]
                   for item in tpu_report["phase_bf16"]["generation"]]
    tpu_report["phase_bf16"]["drift"]["token_match"] = (
        f"{sum(a == b for a, b in zip(fp32_tokens, bf16_tokens))}/{len(fp32_tokens)}")
    tpu_report["decode_trace_count"] = max(
        tpu_report["phase_fp32"]["trace_count"],
        tpu_report["phase_bf16"]["trace_count"])
    tpu_report["status"] = "MEASUREMENTS_COMPLETE"
    DRIVER.fsync_write_json(tpu_report["_report_path"], tpu_report)
    DRIVER.fsync_write_npz(tpu_dir / "tpu_9b_logits.npz", **tpu_logits)

    assert tpu_report["decode_trace_count"] == 1
    assert tpu_report["phase_fp32"]["cache"]["metrics"]["mrel"] < 1e-4
    assert [item["generated_ids"] for item in tpu_report["phase_fp32"]["generation"]] == [
        item["generated_ids"] for item in ref_generation]
    print("E2E_TWO_PHASE_RUNNER_OK")
'''


def check_e2e_two_phase_comparator():
    spec = tiny_spec()
    spec.update(Q_H=16, KV_H=4, H_K=16, H_V=32, DK=8, DV=8)
    flat = build_flat_weights(spec, 16, 4, tie=False)
    flat["lm_head"] = flat["lm_head"].T
    weights = TMP / "weights_e2e_tp8.npz"
    np.savez(weights, **flat)
    env_spec = dict(spec)
    env_spec["cfg"] = tiny_config_dict(spec, 16, 4, tie=False)
    output = TMP / "e2e_tp8"
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    env["XLA_FLAGS"] = (env.get("XLA_FLAGS", "")
                        + " --xla_force_host_platform_device_count=8").strip()
    completed = subprocess.run(
        [sys.executable, "-c", E2E_RUNNER, str(HERE), str(weights),
         json.dumps(env_spec), str(output)],
        capture_output=True, text=True, encoding="utf8", env=env)
    if completed.returncode != 0:
        print(completed.stdout)
        print(completed.stderr)
        raise RuntimeError(f"E2E runner failed rc={completed.returncode}")
    verdict_path = output / "verdict.json"
    compared = subprocess.run(
        [sys.executable, str(HERE / "compare_9b_parity.py"),
         "--model-id", "Qwen/Qwen3.5-9B",
         "--revision", "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
         "--seq-lengths", f"{spec['S']},{spec['S'] + 4}",
         "--ref-report", str(output / "ref" / "ref_9b_report.json"),
         "--ref-logits", str(output / "ref" / "ref_9b_logits.npz"),
         "--tpu-report", str(output / "tpu" / "tpu_9b_report.json"),
         "--tpu-logits", str(output / "tpu" / "tpu_9b_logits.npz"),
         "--output", str(verdict_path)],
        capture_output=True, text=True, encoding="utf8")
    if compared.returncode != 0:
        print(compared.stdout)
        print(compared.stderr)
        raise RuntimeError(f"E2E comparator failed rc={compared.returncode}")
    verdict = json.loads(verdict_path.read_text(encoding="utf8"))
    assert verdict["status"] == "PASS"
    assert verdict["metrics"]["generation_match"] == "6/6"
    assert verdict["metrics"]["cache"]["mrel"] < 1e-4
    log(f"E2E_TP8_TWO_PHASE_COMPARATOR_PASS cache_mrel="
        f"{verdict['metrics']['cache']['mrel']:.3e} generation=6/6")


def check_generation_contract():
    import jax.numpy as jnp
    import qwen38_generation as GEN
    import qwen38_model as MODEL
    import run_9b_tpu as DRIVER
    from qwen_config import load_text_config

    spec = tiny_spec()
    flat = build_flat_weights(spec, 4, 2)
    params = {"layers": {i: {} for i in range(spec["N"])}}
    for key, value in flat.items():
        if key.startswith("L"):
            li, attr = key[1:].split(".", 1)
            params["layers"][int(li)][attr] = jnp.asarray(value)
        else:
            params[key] = jnp.asarray(value)
    cfg = load_text_config(tiny_config_dict(spec, 4, 2))
    geometry = MODEL.make_G(cfg, CHUNK=spec["CHUNK"])
    ids = np.arange(spec["S"], dtype=np.int32) % spec["VOCAB"]
    seqs = {str(spec["S"]): ids.tolist()}
    gens = [{"id": "eos", "input_ids": [1, 2, 3], "sha256": "unused"}]
    prompt = jnp.asarray([[1, 2, 3]], jnp.int32)
    first = int(jnp.argmax(MODEL.prefill_logits(
        params, prompt, geometry, act_dtype="fp32")[0, -1]))
    report = {"_report_path": str(TMP / "generation_eos.json"),
              "phase_fp32": {}}
    DRIVER.run_phase(params, geometry, "fp32", seqs, gens, 3, {first},
                     report, [spec["S"]], spec["S"] - 2, 2)
    row = report["phase_fp32"]["generation"][0]
    assert row["generated_ids"] == [first]
    assert row["stopped_on_eos"] is True
    report = {"_report_path": str(TMP / "generation_cap.json"),
              "phase_fp32": {}}
    DRIVER.run_phase(params, geometry, "fp32", seqs, gens, 2, set(),
                     report, [spec["S"]], spec["S"] - 2, 2)
    assert len(report["phase_fp32"]["generation"][0]["generated_ids"]) == 2
    report = {"_report_path": str(TMP / "generation_zero.json"),
              "phase_fp32": {}}
    DRIVER.run_phase(params, geometry, "fp32", seqs, gens, 0, set(),
                     report, [spec["S"]], spec["S"] - 2, 2)
    assert report["phase_fp32"]["generation"][0]["generated_ids"] == []
    log("GENERATION_FIRST_TOKEN_EOS_AND_CAP_OK")


def check_reference_tied_and_sequences():
    import torch
    from safetensors.torch import save_file
    from run_9b_ref import Streamed9BRef, build_sequences, reference_text_config

    raw = {"text_config": {"tie_word_embeddings": False},
           "tie_word_embeddings": True}
    assert reference_text_config(raw)["tie_word_embeddings"] is True
    path = TMP / "ref_tied.safetensors"
    embed = torch.arange(32, dtype=torch.float32).reshape(8, 4)
    norm = torch.ones(4, dtype=torch.float32)
    save_file({"model.language_model.embed_tokens.weight": embed,
               "model.language_model.norm.weight": norm}, str(path))

    ref = Streamed9BRef.__new__(Streamed9BRef)
    ref.torch = torch
    ref.device = torch.device("cpu")
    ref.verbose = False
    ref.shards_dir = str(TMP)
    ref.config = SimpleNamespace(tie_word_embeddings=True)
    ref.embed = torch.nn.Embedding(8, 4)
    ref.final_norm = torch.nn.LayerNorm(4)
    ref.lm_head = torch.nn.Linear(4, 8, bias=False)
    ref.weight_map = {
        "model.language_model.embed_tokens.weight": path.name,
        "model.language_model.norm.weight": path.name}
    ref._load_toplevel()
    assert ref.lm_head.weight is ref.embed.weight
    assert torch.equal(ref.embed.weight.detach().cpu(), embed)

    class DummyTokenizer:
        def __call__(self, text, add_special_tokens=False):
            ids = [10] if text == "\n" else [ord(char) for char in text]
            return {"input_ids": ids}

    cases = [{"id": f"prompt_{index}", "prompt": chr(65 + index)}
             for index in range(6)]
    built = build_sequences(DummyTokenizer(), cases, (3, 7))
    assert set(built["sequences"]) == {"3", "7"}
    assert len(built["sequences"]["3"]) == 3
    assert len(built["sequences"]["7"]) == 7
    log("REF_TIED_AND_CONFIGURABLE_SEQUENCES_OK")


def check_loader_dtypes_and_single_shard():
    import jax
    import jax.numpy as jnp
    import torch
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    from safetensors.torch import save_file
    import m3_1_loader as LOADER

    bf16_name = "model.language_model.layers.0.linear_attn.in_proj_a.weight"
    a_log_name = "model.language_model.layers.0.linear_attn.A_log"
    norm_name = "model.language_model.layers.0.linear_attn.norm.weight"
    lm_head_name = "lm_head.weight"
    bf16 = torch.tensor([[1.0, -2.0, 0.5], [3.0, 0.25, -4.0]],
                        dtype=torch.bfloat16)
    a_log = torch.tensor([0.0, 1.0, -2.5, 3.1415927], dtype=torch.float32)
    norm = torch.tensor([1.0, 0.5, -0.25], dtype=torch.float32)
    lm_head = torch.arange(15, dtype=torch.float32).reshape(5, 3).to(torch.bfloat16)
    tensors = {
        bf16_name: bf16,
        a_log_name: a_log,
        norm_name: norm,
        lm_head_name: lm_head,
        "model.visual.test": torch.ones(2, dtype=torch.bfloat16),
        "mtp.test": torch.ones(2, dtype=torch.bfloat16),
    }
    devices = np.asarray(jax.devices())
    mesh = Mesh(devices.reshape(1, -1), ("data", "tp"))
    for mode in ("indexed", "single_shard"):
        model_dir = TMP / f"loader_{mode}"
        model_dir.mkdir(parents=True, exist_ok=True)
        shard_path = model_dir / "model.safetensors"
        save_file(tensors, str(shard_path))
        index_path = model_dir / "model.safetensors.index.json"
        if mode == "indexed":
            index_path.write_text(json.dumps({
                "metadata": {"total_size": shard_path.stat().st_size},
                "weight_map": {name: shard_path.name for name in tensors},
            }), encoding="utf8")
        else:
            assert not index_path.exists()
        loaded, _ = LOADER.stream_load(
            str(model_dir), str(index_path), mesh, verbose=False,
            kv_heads=2, tp=devices.size)
        jax.block_until_ready(list(loaded.values()))
        assert set(loaded) == {bf16_name, a_log_name, norm_name, lm_head_name}
        assert loaded[bf16_name].dtype == jnp.bfloat16
        assert loaded[bf16_name].shape == tuple(bf16.shape)
        assert (np.asarray(loaded[bf16_name]).view(np.uint16).tobytes()
                == bf16.view(torch.uint16).numpy().tobytes())
        assert loaded[lm_head_name].dtype == jnp.bfloat16
        assert loaded[lm_head_name].shape == (3, 5)
        assert loaded[lm_head_name].sharding == NamedSharding(
            mesh, PartitionSpec(None, "tp"))
        assert (np.asarray(loaded[lm_head_name]).view(np.uint16).tobytes()
                == lm_head.T.contiguous().view(torch.uint16).numpy().tobytes())
        for name, expected in ((a_log_name, a_log), (norm_name, norm)):
            assert loaded[name].dtype == jnp.float32
            assert loaded[name].shape == tuple(expected.shape)
            assert np.asarray(loaded[name]).tobytes() == expected.numpy().tobytes()
    log("LOADER_MIXED_BF16_FP32_AND_SINGLE_SHARD_OK")


def check_repeat_interleave_contract():
    import jax
    import jax.numpy as jnp
    import qwen35_jax as QJ

    for shape, axis, repeats in (((1, 4, 1, 16), 1, 4),
                                 ((1, 1, 16, 8), 2, 2)):
        x = jnp.arange(int(np.prod(shape)), dtype=jnp.float32).reshape(shape)
        actual = QJ._repeat_interleave(x, repeats, axis=axis)
        expected = jnp.repeat(x, repeats, axis=axis)
        assert np.array_equal(np.asarray(actual), np.asarray(expected))
        jaxpr = str(jax.make_jaxpr(
            lambda value: QJ._repeat_interleave(value, repeats, axis=axis))(x))
        assert "gather[" in jaxpr
        for line in jaxpr.splitlines():
            if "= broadcast_in_dim" in line:
                assert line.split("=", 1)[0].count(",") != 4
    log("REPEAT_INTERLEAVE_GATHER_OK")


def check_tp_sharding(spec, q_heads, kv_heads, tie, tp):
    tie_label = "tied" if tie else "untied"
    label = f"tp{tp}_q{q_heads}_kv{kv_heads}_{tie_label}"
    spec = dict(spec)
    spec["VOCAB"] += tp
    spec["TP"] = tp
    flat = build_flat_weights(spec, q_heads, kv_heads, tie=tie)
    if not tie:
        flat["lm_head"] = flat["lm_head"].T
    weights = TMP / f"weights_{label}.npz"
    np.savez(weights, **flat)
    env_spec = dict(spec)
    env_spec["cfg"] = tiny_config_dict(spec, q_heads, kv_heads, tie=tie)
    output = TMP / f"{label}_report.json"
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    env["XLA_FLAGS"] = (env.get("XLA_FLAGS", "")
                        + f" --xla_force_host_platform_device_count={tp}").strip()
    completed = subprocess.run(
        [sys.executable, "-c", TP8_RUNNER, str(HERE), str(weights),
         json.dumps(env_spec), str(output)],
        capture_output=True, text=True, encoding="utf8", env=env)
    if completed.returncode != 0:
        print(completed.stdout)
        print(completed.stderr)
        raise RuntimeError(f"TP={tp} {label} runner failed rc={completed.returncode}")
    report = json.loads(output.read_text(encoding="utf8"))
    assert report["devices"] == report["tp"] == tp
    assert report["tied"] is tie
    assert report["embed_shards"] == report["lm_head_shards"] == tp
    assert report["kv_shards"] == tp
    assert report["kv_replicated"] is (kv_heads % tp != 0)
    assert report["run_phase_trace_count"] == 1
    log(f"{label.upper()}_OK embed={report['embed_shape']} "
        f"lm_head={report['lm_head_shape']} kv_replicated={report['kv_replicated']} "
        f"cache_fp32={report['cache_consistency']['fp32']:.3e} "
        f"cache_fp32_mrel={report['cache_mrel']['fp32']:.3e} "
        f"cache_bf16={report['cache_consistency']['bf16']:.3e} "
        f"cache_bf16_mrel={report['cache_mrel']['bf16']:.3e} "
        f"run_phase_trace={report['run_phase_trace_count']} "
        f"generated={report['run_phase_generated_tokens']}")


def main():
    # ---- 1. real metadata parse + TP plan ----
    from qwen_config import load_text_config
    p27 = ensure_config("Qwen/Qwen3.8-27B",
                        "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
                        "config_27b.json")
    p9 = ensure_config("Qwen/Qwen3.5-9B",
                       "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
                       "config_9b.json")
    p4 = ensure_config("Qwen/Qwen3.5-4B",
                       "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
                       "config_4b.json")
    p08 = ensure_config("Qwen/Qwen3.5-0.8B",
                        "2fc06364715b967f1860aea9cf38778875588b17",
                        "config_08b.json")
    p2 = ensure_config("Qwen/Qwen3.5-2B",
                       "15852e8c16360a2fea060d615a32b45270f8a8fc",
                       "config_2b.json")
    c27 = load_text_config(p27, model_id="Qwen/Qwen3.8-27B")
    c9 = load_text_config(p9, model_id="Qwen/Qwen3.5-9B")
    c4 = load_text_config(p4, model_id="Qwen/Qwen3.5-4B")
    c08 = load_text_config(p08, model_id="Qwen/Qwen3.5-0.8B")
    c2 = load_text_config(p2, model_id="Qwen/Qwen3.5-2B")
    assert (c27.num_hidden_layers, c27.num_full_layers, c27.num_linear_layers) == (64, 16, 48)
    assert (c9.num_hidden_layers, c9.num_full_layers, c9.num_linear_layers) == (32, 8, 24)
    assert (c4.num_hidden_layers, c4.num_full_layers, c4.num_linear_layers) == (32, 8, 24)
    assert c27.layer_types[3] == c9.layer_types[3] == c4.layer_types[3] == "full_attention"
    assert c08.expected_text_tensor_count() == 320
    assert c2.expected_text_tensor_count() == 320
    assert c4.expected_text_tensor_count() == 426
    assert c9.expected_text_tensor_count() == 427
    assert c27.expected_text_tensor_count() == 851
    assert (c27.hidden_size, c9.hidden_size, c4.hidden_size) == (5120, 4096, 2560)
    assert (c27.intermediate_size, c9.intermediate_size, c4.intermediate_size) == (17408, 12288, 9216)
    assert (c27.num_attention_heads, c9.num_attention_heads, c4.num_attention_heads) == (24, 16, 16)
    assert c27.num_key_value_heads == c9.num_key_value_heads == c4.num_key_value_heads == 4
    assert c27.rotary_dim == c9.rotary_dim == c4.rotary_dim == 64
    assert c27.tie_word_embeddings is False and c9.tie_word_embeddings is False
    assert c4.tie_word_embeddings is True
    assert c27.is_vl_wrapper and c9.is_vl_wrapper and c4.is_vl_wrapper
    assert (c4.linear_num_key_heads, c4.linear_num_value_heads) == (16, 32)
    assert (c4.linear_key_head_dim, c4.linear_value_head_dim) == (128, 128)
    plan27, plan9, plan4 = c27.tp_sharding_plan(8), c9.tp_sharding_plan(8), c4.tp_sharding_plan(8)
    assert plan27["needs_kv_replication"] and plan9["needs_kv_replication"] and plan4["needs_kv_replication"]
    assert not plan27["needs_head_padding"] and not plan9["needs_head_padding"] and not plan4["needs_head_padding"]
    plan4_tp1 = c4.tp_sharding_plan(1)
    assert not plan4_tp1["needs_kv_replication"] and not plan4_tp1["needs_head_padding"]
    log("PARSE_OK 0.8B(320,tied) 2B(320,tied) 4B(426,tied) "
        "9B(427,untied) 27B(851,untied) kv_replication=tp8, head_padding=none")

    # ---- 2. transformers AutoConfig compatibility ----
    import transformers
    from transformers import AutoConfig
    cfgdir = TMP / "cfg9b_autoconfig"
    cfgdir.mkdir(parents=True, exist_ok=True)
    (cfgdir / "config.json").write_bytes(p9.read_bytes())
    cfg = AutoConfig.from_pretrained(str(cfgdir))
    t = getattr(cfg, "text_config", cfg)
    log(f"TRANSFORMERS_OK version={transformers.__version__} "
        f"model_type={cfg.model_type} text_layers={t.num_hidden_layers} "
        f"hidden={t.hidden_size} heads={t.num_attention_heads}/"
        f"{t.num_key_value_heads}")

    check_reference_tied_and_sequences()

    # ---- 3. v1.0 vs v1.1 exact fp32 equivalence ----
    spec = tiny_spec()
    flat = build_flat_weights(spec, spec["Q_H"], spec["KV_H"])
    o10 = run_runner("v10", LATEST, flat, spec, TMP / "out_v10.npz")
    o11 = run_runner("v11", HERE, flat, spec, TMP / "out_v11.npz")
    d_pref = max_abs(o10["prefill_all"], o11["prefill_all"])
    d_last = max_abs(o10["prefill_last"], o11["prefill_last"])
    d_dec = max_abs(o10["decode_logits"], o11["decode_logits"])
    cc10 = max_abs(o10["decode_logits"], o10["full_last"][:, -1:, :])
    cc11 = max_abs(o11["decode_logits"], o11["full_last"][:, -1:, :])
    assert max(d_pref, d_last, d_dec) < 1e-6, (d_pref, d_last, d_dec)
    log(f"EQUIV_v10_vs_v11_FP32 max_abs_diff prefill_all={d_pref:.3e} "
        f"prefill_last={d_last:.3e} decode={d_dec:.3e} "
        f"(cache_consistency v1.0={cc10:.3e} v1.1={cc11:.3e})")

    # ---- 4. 9B-proportioned tiny hybrid: fp32 vs bf16 + tie ----
    import jax.numpy as jnp
    import qwen38_model as M
    import qwen38_generation as GEN
    import qwen38_decode as DEC
    from m3_1_kaggle import pack_params

    spec9 = dict(tiny_spec())
    spec9.update(Q_H=8, KV_H=2)  # 4:1 GQA like 9B's 16:4
    cfg9 = load_text_config(tiny_config_dict(spec9, 8, 2))
    G9 = M.make_G(cfg9, CHUNK=spec9["CHUNK"])
    flat9 = build_flat_weights(spec9, 8, 2)

    def nested(flat):
        params = {"layers": {i: {} for i in range(spec9["N"])}}
        for k, v in flat.items():
            if k.startswith("L"):
                li, attr = k[1:].split(".", 1)
                params["layers"][int(li)][attr] = jnp.asarray(v)
            else:
                params[k] = jnp.asarray(v)
        return params

    params9 = nested(flat9)
    rng = np.random.RandomState(11)
    ids9 = jnp.asarray(rng.randint(0, spec9["VOCAB"], (1, spec9["S"])), jnp.int32)
    nxt9 = jnp.asarray([[3]], jnp.int32)
    ids9_ext = jnp.concatenate([ids9, nxt9], axis=1)
    res = {}
    for mode in ("fp32", "bf16"):
        last, cache = GEN.prefill_with_cache(params9, ids9, G9,
                                             cache_capacity=spec9["S"] + 4,
                                             act_dtype=mode)
        dec, _ = DEC.decode_step(params9, nxt9, jnp.asarray(spec9["S"], jnp.int32),
                                 cache, G9, act_dtype=mode)
        full, _ = GEN.prefill_with_cache(params9, ids9_ext, G9,
                                         cache_capacity=spec9["S"] + 5,
                                         act_dtype=mode)
        assert bool(jnp.isfinite(last).all()) and bool(jnp.isfinite(dec).all())
        cc = float(jnp.max(jnp.abs(dec - full[:, -1:, :])))
        res[mode] = (np.asarray(last), np.asarray(dec), cc)
        log(f"TINY9B_{mode} last_shape={tuple(last.shape)} decode_shape={tuple(dec.shape)} "
            f"finite=yes cache_consistency_max_abs={cc:.3e}")
    a = res["fp32"][0].reshape(-1).astype(np.float64)
    b = res["bf16"][0].reshape(-1).astype(np.float64)
    cos = float(np.dot(a, b) / (math.sqrt(np.dot(a, a)) * math.sqrt(np.dot(b, b))))
    drift = float(np.max(np.abs(a - b)))
    log(f"TINY9B_bf16_vs_fp32 cosine={cos:.9f} max_abs_drift={drift:.3e}")

    # tie_word_embeddings paths
    flat_tied = build_flat_weights(spec9, 8, 2, tie=True)
    tied_flat = {k: jnp.asarray(v) for k, v in flat_tied.items()}
    tied_flat = {k.replace("L", "model.language_model.layers.", 1):
                 v for k, v in tied_flat.items() if k.startswith("L")} | {
        k: v for k, v in tied_flat.items() if not k.startswith("L")}
    tied_flat["model.language_model.embed_tokens.weight"] = tied_flat.pop("embed")
    tied_flat["model.language_model.norm.weight"] = tied_flat.pop("final_norm")
    cfg_tied = load_text_config(tiny_config_dict(spec9, 8, 2, tie=True))
    p_tied = pack_params(dict(tied_flat), cfg_tied, verbose=False)
    expected = np.transpose(np.asarray(tied_flat["model.language_model.embed_tokens.weight"]))
    assert np.array_equal(np.asarray(p_tied["lm_head"]), expected)
    log("PACK_TIED_OK lm_head == embed.T when lm_head absent and tie=True")
    cfg_untied = load_text_config(tiny_config_dict(spec9, 8, 2, tie=False))
    try:
        pack_params(dict(tied_flat), cfg_untied, verbose=False)
        raise AssertionError("expected missing lm_head failure")
    except RuntimeError as e:
        log(f"PACK_UNTIED_FAIL_CLOSED_OK {str(e)[:60]}")

    check_loader_dtypes_and_single_shard()
    check_repeat_interleave_contract()
    check_fp32_prefill_precision()
    check_generation_contract()
    check_e2e_two_phase_comparator()
    spec_mesh = dict(spec9)
    spec_mesh.update(H_K=16, H_V=32, DK=8, DV=8)
    spec_kv4 = dict(spec_mesh)
    spec_kv4.update(Q_H=16, KV_H=4)
    check_tp_sharding(spec_kv4, 16, 4, tie=False, tp=8)
    check_tp_sharding(spec_kv4, 16, 4, tie=True, tp=8)
    check_tp_sharding(spec_mesh, 8, 2, tie=False, tp=8)
    check_tp_sharding(spec_mesh, 8, 2, tie=True, tp=8)
    check_tp_sharding(spec_mesh, 8, 2, tie=False, tp=1)

    log("ALL_V1_1_CPU_TESTS_PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
