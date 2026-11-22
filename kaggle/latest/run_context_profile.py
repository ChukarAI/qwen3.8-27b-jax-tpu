"""Bounded accurate-mode context ladder: HBM, timing and long-cache consistency.

Diagnostic characterization only. It exercises the accepted FP32-arithmetic path
on longer synthetic contexts and does not replace reference parity. Every stage
saves its raw complete logit vectors and is evaluated at the unchanged gate.
"""
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT = Path('/kaggle/working/context_profile_results'); OUT.mkdir(parents=True, exist_ok=True)
START = time.monotonic()
GUARD_S = 8400
LADDER = (512, 1024)
CONSISTENCY_LENGTH = 512
CONSISTENCY_STEPS = 16
GATE_MREL, GATE_COS = 5e-3, 0.999
report = {'status': 'STARTING', 'started_at_utc': datetime.now(timezone.utc).isoformat(),
          'mode': 'FP32 activations/caches, BF16 stored matrices, highest matmul precision',
          'scope': 'diagnostic context/memory/performance characterization, not reference parity',
          'stages': []}


def save():
    report['elapsed_s'] = time.monotonic() - START
    target = OUT / 'report.json'; temp = target.with_suffix('.tmp')
    temp.write_text(json.dumps(report, indent=2), encoding='utf8'); temp.replace(target)


def main():
    import numpy as np
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    from huggingface_hub import snapshot_download
    import qwen35_jax as QJ
    import qwen38_generation as GEN
    import qwen38_decode as DEC
    import m3_1_loader as LOADER
    import m3_1_kaggle as PACK
    from logit_capture import capture_logits
    from m3_2_ref import mrel_cos
    from run_reference_recovery import verify_inputs

    def memory():
        out = {'devices': []}
        for device in jax.local_devices():
            try:
                stats = {k: int(v) for k, v in (device.memory_stats() or {}).items()}
            except Exception as error:
                stats = {'error': type(error).__name__}
            out['devices'].append({'id': device.id, 'kind': str(device.device_kind), **stats})
        try:
            arrays = jax.live_arrays()
            out.update(live_arrays=len(arrays), live_bytes=int(sum(a.nbytes for a in arrays)))
        except Exception as error:
            out['live_error'] = type(error).__name__
        return out

    assert jax.default_backend() == 'tpu' and len(jax.devices()) == 8
    root = Path(__file__).resolve().parent
    pin = json.loads((root / 'checkpoint.json').read_text())
    text = json.loads((root / 'text_acceptance.json').read_text())
    context = json.loads((root / 'context_reference.json').read_text())
    assert text['model_id'] == pin['model_id'] == context['model_id']
    assert text['revision'] == pin['revision'] == context['revision']
    pinned_ids = {row['length']: row['ids_sha256'] for row in context['lengths']}
    report.update(model_id=pin['model_id'], revision=pin['revision'],
                  source=json.loads((root / 'source_manifest.json').read_text()),
                  environment={'jax': jax.__version__, 'host_rss_start_gb': LOADER.host_rss_gb(),
                               'devices': [str(d.device_kind) for d in jax.devices()]},
                  gate={'mrel_lt': GATE_MREL, 'cosine_gt': GATE_COS},
                  memory_start=memory())
    save()
    with np.load(root / 'precision_oracle.npz', allow_pickle=False) as oracle:
        def accurate_dot(x, w):
            with jax.default_matmul_precision('highest'):
                return x @ w.astype(jnp.float32).T
        probes = {'dot': jax.jit(accurate_dot)(jnp.asarray(oracle['x']), jnp.asarray(oracle['w']).view(jnp.bfloat16)),
                  'silu': jax.jit(QJ._silu)(jnp.asarray(oracle['activation_x'])),
                  'sigmoid': jax.jit(QJ._sigmoid)(jnp.asarray(oracle['activation_x']))}
        report['precision_microcheck'] = []
        for name, value in probes.items():
            mr, co = mrel_cos(value, oracle[name])
            row = {'kind': name, 'mrel': mr, 'cosine': co}
            report['precision_microcheck'].append(row); save()
            assert mr < 1e-5 and co > 0.999999, row
    print('CONTEXT_TPU_MICROCHECK_PASS', json.dumps(report['precision_microcheck']), flush=True)
    matches = [p for p in Path('/kaggle/input').rglob('report.json')
               if hashlib.sha256(p.read_bytes()).hexdigest() == 'beb07637d5d4edcbf70ac41fb49d77c24839fac2755b9259cde8c1d99a1ce110']
    assert len(matches) == 1
    old, _, _ = verify_inputs(matches[0].parent, pin)
    report['input_sha256'] = old['input_sha256']; save()
    dest = snapshot_download(pin['model_id'], revision=pin['revision'], local_dir='/tmp/context_profile_weights',
                             max_workers=4, allow_patterns=['*.safetensors', '*.json'])
    index = Path(dest) / 'model.safetensors.index.json'
    assert hashlib.sha256(index.read_bytes()).hexdigest() == pin['index_sha256']
    assert hashlib.sha256((Path(dest) / 'config.json').read_bytes()).hexdigest() == pin['config_sha256']
    assert hashlib.sha256((Path(dest) / 'generation_config.json').read_bytes()).hexdigest() == \
        hashlib.sha256((root / 'generation_config.json').read_bytes()).hexdigest()
    mesh = Mesh(np.asarray(jax.devices()).reshape(1, 8), ('data', 'tp'))
    repl = NamedSharding(mesh, PartitionSpec())
    load_started = time.monotonic()
    flat, peak_rss = LOADER.stream_load(dest, str(index), mesh, verbose=True)
    assert len(flat) == 851
    assert all(v.dtype == jnp.bfloat16 for v in flat.values() if v.ndim == 2)
    report['stored_weight_dtypes'] = {str(dtype): sum(v.dtype == dtype for v in flat.values())
                                      for dtype in set(v.dtype for v in flat.values())}
    params = PACK.pack_params(flat); del flat
    params = dict(params); params['layers'] = {i: dict(w) if (i + 1) % 4 == 0 else w for i, w in params['layers'].items()}
    for i, w in params['layers'].items():
        if (i + 1) % 4 == 0:
            for key in ('self_attn.k_proj.weight', 'self_attn.v_proj.weight'):
                w[key] = jax.device_put(w[key], repl)
    gc.collect()
    report['load'] = {'seconds': time.monotonic() - load_started, 'host_rss_peak_gb': peak_rss,
                      'memory_after_load': memory()}
    save(); print('CONTEXT_TPU_LOADED', json.dumps(report['load']), flush=True)

    base = []
    for case in text['cases']:
        values = np.asarray(case['input_ids'], np.int32)
        assert hashlib.sha256(values.tobytes()).hexdigest() == case['input_sha256']
        base.extend(int(v) for v in values.reshape(-1)); base.append(198)
    base = np.asarray(base, np.int32)
    assert context['prompt_construction']['base_tokens'] == int(base.size)
    assert context['prompt_construction']['base_sha256'] == hashlib.sha256(base.tobytes()).hexdigest()
    report['prompt_construction'] = {'source': 'pinned text_acceptance cases concatenated with separator token 198',
                                     'base_tokens': int(base.size),
                                     'base_sha256': hashlib.sha256(base.tobytes()).hexdigest()}
    save()
    G = PACK.get_G(S=128)._asdict()

    def long_ids(length):
        repeats = (length + base.size - 1) // base.size
        return np.tile(base, repeats)[:length][None, :].astype(np.int32)

    traces = []
    def decode(p, t, pos, c):
        traces.append(1)
        return DEC.decode_step(p, t, pos, c, G, compute_dtype=jnp.float32)
    step = jax.jit(decode, out_shardings=repl)

    for length in LADDER:
        stage = {'length': length, 'capacity': length + 32, 'status': 'STARTING'}
        report['stages'].append(stage); save()
        if time.monotonic() - START > GUARD_S:
            stage['status'] = 'SKIPPED_TIME_GUARD'; save(); print('CONTEXT_TPU_SKIP', length, flush=True); continue
        ids = long_ids(length)
        stage['input_sha256'] = hashlib.sha256(ids.tobytes()).hexdigest()
        assert stage['input_sha256'] == pinned_ids[length]
        capacity = length + 32
        prefill = jax.jit(lambda p, x: GEN.prefill_with_cache(
            p, x, G, cache_capacity=capacity, compute_dtype=jnp.float32), out_shardings=repl)
        traces_before = len(traces)
        try:
            cold_started = time.monotonic()
            logits_cold, cache = prefill(params, jnp.asarray(ids)); logits_cold.block_until_ready()
            stage['prefill_cold_seconds'] = time.monotonic() - cold_started
            cold_host = np.asarray(jax.device_get(logits_cold))
            stage['prefill_vector'] = capture_logits(OUT / f'prefill{length}.npz', cold_host)
            stage['memory_after_cold_prefill'] = memory(); save()
            print('CONTEXT_TPU_PREFILL', length, stage['prefill_cold_seconds'], flush=True)
            warm_started = time.monotonic()
            logits_warm, cache_warm = prefill(params, jnp.asarray(ids)); logits_warm.block_until_ready()
            stage['prefill_warm_seconds'] = time.monotonic() - warm_started
            warm_host = np.asarray(jax.device_get(logits_warm))
            stage['warm_bitwise_equal'] = bool(np.array_equal(cold_host, warm_host))
            stage['prefill_warm_vector'] = capture_logits(OUT / f'prefill{length}_warm.npz', warm_host)
            stage['memory_after_warm_prefill'] = memory(); save()
            print('CONTEXT_TPU_PREFILL_WARM', length, stage['prefill_warm_seconds'],
                  stage['warm_bitwise_equal'], flush=True)
            del cache, logits_cold, logits_warm, cold_host
            token = int(ids[0, -1]); times = []
            for offset in range(8):
                t, pos, cache_warm = GEN.prepare_decode_inputs(
                    jnp.array([[token]], jnp.int32), jnp.array(length + offset, jnp.int32), cache_warm, repl)
                began = time.monotonic(); logits, cache_warm = step(params, t, pos, cache_warm)
                logits.block_until_ready(); times.append(time.monotonic() - began)
            stage['decode_seconds'] = times
            stage['decode_trace_count'] = len(traces) - traces_before
            stage['memory_after_decode'] = memory()
            assert len(traces) - traces_before == 1, 'Decode retraced within a stage'
            save(); print('CONTEXT_TPU_DECODE', length, json.dumps(times), flush=True)
            del cache_warm, logits
            if length == CONSISTENCY_LENGTH:
                row = {'status': 'STARTING', 'steps': CONSISTENCY_STEPS, 'prefix_length': length - CONSISTENCY_STEPS}
                stage['consistency'] = row; save()
                try:
                    k = CONSISTENCY_STEPS
                    prefix = ids[:, :length - k]
                    row['prefix_sha256'] = hashlib.sha256(prefix.tobytes()).hexdigest()
                    began = time.monotonic()
                    logits_prefix, cache_prefix = prefill(params, jnp.asarray(prefix))
                    logits_prefix.block_until_ready()
                    row['prefix_prefill_seconds'] = time.monotonic() - began
                    for offset in range(k):
                        token = int(ids[0, length - k + offset])
                        t, pos, cache_prefix = GEN.prepare_decode_inputs(
                            jnp.array([[token]], jnp.int32), jnp.array(length - k + offset, jnp.int32),
                            cache_prefix, repl)
                        logits_prefix, cache_prefix = step(params, t, pos, cache_prefix)
                        logits_prefix.block_until_ready()
                    final_host = np.asarray(jax.device_get(logits_prefix))
                    row['final_vector'] = capture_logits(OUT / 'consistency_final.npz', final_host)
                    mrel, cosine = mrel_cos(final_host, warm_host)
                    top1_final = int(np.argmax(final_host.reshape(-1)))
                    top1_full = int(np.argmax(warm_host.reshape(-1)))
                    row.update(status='COMPLETE', mrel=mrel, cosine=cosine, top1_match=top1_final == top1_full,
                               top1_final=top1_final, top1_full=top1_full,
                               gate_pass=bool(mrel < GATE_MREL and cosine > GATE_COS))
                    del cache_prefix, logits_prefix
                except Exception as error:
                    row.update(status='ERROR', error_type=type(error).__name__, error=str(error))
                save(); print('CONTEXT_TPU_CONSISTENCY', json.dumps(row), flush=True)
            stage['status'] = 'COMPLETE'; save()
        except Exception as error:
            stage['status'] = 'ERROR'; stage['error_type'] = type(error).__name__; stage['error'] = str(error)
            save(); print('CONTEXT_TPU_STAGE_ERROR', length, type(error).__name__, str(error), flush=True)
        finally:
            try:
                gc.collect(); jax.clear_caches()
            except Exception:
                pass
    statuses = [stage['status'] for stage in report['stages']]
    report['status'] = 'MEASUREMENTS_COMPLETE' if all(s == 'COMPLETE' for s in statuses) else 'PARTIAL'
    save(); print('CONTEXT_TPU_DONE', report['status'], flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        report.update(status='ERROR', error_type=type(error).__name__, error=str(error)); save(); raise
