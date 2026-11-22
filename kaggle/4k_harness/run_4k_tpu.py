"""4K FP32 diagnostic TPU harness — PREPARED, NOT EXECUTED.

Establishes all-position logits parity at 4096 tokens on the frozen November 6
source. The harness never edits frozen layer arithmetic: prefill cache capture
reuses qwen38_generation.prefill_layer_with_cache, decode reuses
qwen38_decode.decode_step, and lm_head is applied in bounded chunks so a
4.07 GB device-resident logits tensor is not required.

Run only after P1 authorization. See PLAN.md for gates and abort conditions.
"""
import argparse
from collections.abc import Mapping
from datetime import datetime, timezone
import gc
import hashlib
import json
import numbers
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
for candidate in (HERE, HERE.parent / 'latest', Path('/kaggle/working')):
    if (candidate / 'qwen35_jax.py').exists():
        sys.path.insert(0, str(candidate))
        break

from harness_contract import (
    CHUNK, COMPILE_BUDGET_S, DECODE_STEPS, EXPECTED_COMPILES, EXPECTED_DEVICES,
    EXPECTED_DECODE_TRACES, HBM_GATE_BYTES, LENGTH, VOCAB)


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def build_ids(latest, pin):
    import numpy as np
    cases = load_json(latest / 'text_acceptance.json')
    assert cases['model_id'] == pin['model_id'] and cases['revision'] == pin['revision']
    base = []
    for case in cases['cases']:
        values = np.asarray(case['input_ids'], np.int32)
        assert sha256(values.tobytes()) == case['input_sha256'], case['id']
        base.extend(int(v) for v in values.reshape(-1))
        base.append(pin['prompt_construction']['separator'])
    base = np.asarray(base, np.int32)
    assert base.size == pin['prompt_construction']['base_tokens']
    assert sha256(base.tobytes()) == pin['prompt_construction']['base_sha256']
    repeats = (LENGTH + base.size - 1) // base.size
    ids = np.tile(base, repeats)[:LENGTH][None, :].astype(np.int32)
    assert ids.shape == (pin['batch'], LENGTH)
    assert sha256(ids.tobytes()) == pin['ids_sha256']
    return ids


def verify_tokenizer(dest, pin):
    dest = Path(dest)
    for name, expected in pin['tokenizer_hashes'].items():
        path = dest / name
        assert path.exists(), f'missing tokenizer file {name}'
        assert sha256(path.read_bytes()) == expected, f'tokenizer hash mismatch {name}'


class HarnessTelemetryError(RuntimeError):
    pass


def memory_snapshot():
    import jax
    devices = []
    for device in jax.local_devices():
        try:
            stats = device.memory_stats()
        except Exception as error:
            devices.append({'id': device.id, 'kind': str(device.device_kind),
                            'memory_stats': None, 'memory_error': type(error).__name__})
            continue
        devices.append({'id': device.id, 'kind': str(device.device_kind),
                        'memory_stats': stats})
    out = {'devices': devices}
    try:
        arrays = jax.live_arrays()
        out.update(live_arrays=len(arrays), live_bytes=int(sum(a.nbytes for a in arrays)))
    except Exception as error:
        out['live_error'] = type(error).__name__
    return out


def _require_nonnegative_int(value, label):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise HarnessTelemetryError(
            f'{label} must be an integer, got {type(value).__name__}')
    value = int(value)
    if value < 0:
        raise HarnessTelemetryError(f'{label} must be nonnegative, got {value}')
    return value


def validate_memory_snapshot(snapshot):
    """Fail closed: every one of the 8 devices must report peak_bytes_in_use."""
    if not isinstance(snapshot, Mapping):
        raise HarnessTelemetryError('memory snapshot must be a mapping')
    devices = snapshot.get('devices')
    if not isinstance(devices, list):
        raise HarnessTelemetryError('memory snapshot devices must be a list')
    if len(devices) != EXPECTED_DEVICES:
        raise HarnessTelemetryError(
            f'expected {EXPECTED_DEVICES} devices, got {len(devices)}')
    rows = []
    seen = set()
    for index, row in enumerate(devices):
        if not isinstance(row, Mapping):
            raise HarnessTelemetryError(f'device[{index}] must be a mapping')
        device_id = _require_nonnegative_int(row.get('id'), f'device[{index}].id')
        if device_id in seen:
            raise HarnessTelemetryError(f'duplicate device id {device_id}')
        seen.add(device_id)
        stats = row.get('memory_stats')
        if not isinstance(stats, Mapping):
            raise HarnessTelemetryError(
                f'device {device_id} memory_stats must be a mapping, got '
                f'{type(stats).__name__}')
        if 'peak_bytes_in_use' not in stats:
            raise HarnessTelemetryError(
                f'device {device_id} missing peak_bytes_in_use')
        peak = _require_nonnegative_int(
            stats['peak_bytes_in_use'], f'device {device_id} peak_bytes_in_use')
        rows.append({'id': device_id, 'kind': str(row.get('kind', '')),
                     'peak_bytes_in_use': peak, 'memory_stats': dict(stats)})
    return rows


def validated_snapshot():
    snapshot = memory_snapshot()
    rows = validate_memory_snapshot(snapshot)
    clean = {key: value for key, value in snapshot.items() if key != 'devices'}
    clean['devices'] = [
        {'id': row['id'], 'kind': row['kind'],
         'peak_bytes_in_use': row['peak_bytes_in_use'],
         'memory_stats': {
             key: (int(value) if isinstance(value, numbers.Integral)
                   and not isinstance(value, bool) else value)
             for key, value in row['memory_stats'].items()}}
        for row in rows]
    peaks = [row['peak_bytes_in_use'] for row in rows]
    return clean, rows, peaks


def hbm_gate_passes(max_peak_bytes):
    max_peak_bytes = _require_nonnegative_int(max_peak_bytes, 'max_peak_bytes')
    return max_peak_bytes < HBM_GATE_BYTES


class CompileBudget:
    def __init__(self, report, save, budget_s):
        self.report = report
        self.save = save
        self.budget_s = budget_s
        self.rows = report.setdefault('compiles', [])

    def compile(self, label, build_lowered):
        started = time.monotonic()
        executable = build_lowered().compile()
        seconds = time.monotonic() - started
        row = {'label': label, 'seconds': seconds, 'budget_s': self.budget_s}
        self.rows.append(row)
        self.save()
        print('FOURK_COMPILE', json.dumps(row), flush=True)
        if seconds > self.budget_s:
            raise RuntimeError(f'compile budget exceeded: {label} {seconds:.1f}s')
        return executable


def prefill_hidden_cached(params, input_ids, G, cache_capacity, compute_dtype):
    """Mirror qwen38_generation._prefill_with_cache but return all hidden states."""
    import jax
    import jax.numpy as jnp
    import qwen35_jax as QJ
    import qwen38_generation as GEN
    import qwen38_model as MODEL

    with jax.default_matmul_precision('highest'):
        ids = jnp.asarray(input_ids, dtype=jnp.int32)
        hs = params['embed'][ids].astype(compute_dtype)
        cache = {'gdn': {}, 'kv': {}}
        for i in range(G['N_LAYERS']):
            hs, entry = GEN.prefill_layer_with_cache(
                hs, params['layers'][i], G, i, cache_capacity=cache_capacity)
            cache['kv' if MODEL.layer_is_full(i, G) else 'gdn'][i] = entry
        hidden = QJ._rms1w(hs, params['final_norm'])
        return hidden, cache


def main(args, report, save):
    import numpy as np
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    from huggingface_hub import snapshot_download
    import qwen38_decode as DEC
    import m3_1_loader as LOADER
    import m3_1_kaggle as PACK
    import qwen38_generation as GEN

    pin = load_json(HERE / 'pinned_4k_inputs.json')
    latest = HERE.parent / 'latest'
    if int(pin['gates']['peak_hbm_gb_less_than'] * 1_000_000_000) != HBM_GATE_BYTES:
        raise RuntimeError('pinned HBM threshold disagrees with harness contract')
    if pin['decode_steps'] != DECODE_STEPS:
        raise RuntimeError('pinned decode steps disagree with harness contract')
    if pin['expected_decode_traces'] != EXPECTED_DECODE_TRACES:
        raise RuntimeError('pinned decode traces disagree with harness contract')
    ids = build_ids(latest, pin)

    assert jax.default_backend() == 'tpu' and len(jax.devices()) == EXPECTED_DEVICES
    report.update(
        mode='FP32 activations/caches, BF16 stored matrices, highest matmul precision',
        scope='4K diagnostic parity harness; prepared in P0, not executed',
        model_id=pin['model_id'], revision=pin['revision'],
        input={'length': LENGTH, 'batch': pin['batch'], 'ids_sha256': sha256(ids.tobytes())},
        tokenizer_hashes=pin['tokenizer_hashes'],
        gates=pin['gates'], compile_budget_s=COMPILE_BUDGET_S,
        hbm_gate_bytes=HBM_GATE_BYTES,
        environment={'jax': jax.__version__, 'host_rss_start_gb': LOADER.host_rss_gb(),
                     'devices': [str(d.device_kind) for d in jax.devices()]},
    )
    save()

    dest = snapshot_download(
        pin['model_id'], revision=pin['revision'], local_dir='/tmp/4k_weights',
        max_workers=4, allow_patterns=['*.safetensors', '*.json', '*.txt', '*.jinja'])
    verify_tokenizer(dest, pin)
    index = Path(dest) / 'model.safetensors.index.json'
    pin_ckpt = load_json(latest / 'checkpoint.json')
    assert sha256(index.read_bytes()) == pin_ckpt['index_sha256']
    assert sha256((Path(dest) / 'config.json').read_bytes()) == pin_ckpt['config_sha256']
    assert sha256((Path(dest) / 'generation_config.json').read_bytes()) == sha256(
        (latest / 'generation_config.json').read_bytes())

    mesh = Mesh(np.asarray(jax.devices()).reshape(1, 8), ('data', 'tp'))
    repl = NamedSharding(mesh, PartitionSpec())
    load_started = time.monotonic()
    flat, peak_rss = LOADER.stream_load(dest, str(index), mesh, verbose=True)
    assert len(flat) == 851
    params = dict(PACK.pack_params(flat))
    del flat
    params['layers'] = {
        i: dict(w) if (i + 1) % 4 == 0 else w for i, w in params['layers'].items()}
    for i, weights in params['layers'].items():
        if (i + 1) % 4 == 0:
            for key in ('self_attn.k_proj.weight', 'self_attn.v_proj.weight'):
                weights[key] = jax.device_put(weights[key], repl)
    gc.collect()
    load_snapshot, _, _ = validated_snapshot()
    report['load'] = {'seconds': time.monotonic() - load_started,
                      'host_rss_peak_gb': peak_rss, 'memory': load_snapshot}
    save()
    print('FOURK_LOADED', json.dumps(report['load']), flush=True)

    G = PACK.get_G(S=128)._asdict()
    capacity = pin['cache_capacity']
    budget = CompileBudget(report, save, COMPILE_BUDGET_S)

    def note_stage(tag):
        snapshot, device_rows, peaks = validated_snapshot()
        max_peak = max(peaks)
        row = {'tag': tag, 'peak_hbm_bytes': max_peak,
               'peak_hbm_gb': max_peak / 1e9,
               'device_peaks': [
                   {'id': device_row['id'],
                    'peak_bytes_in_use': device_row['peak_bytes_in_use']}
                   for device_row in device_rows],
               'memory': snapshot}
        report.setdefault('stages', []).append(row)
        save()
        print('FOURK_MEMORY', tag, max_peak, flush=True)
        if not hbm_gate_passes(max_peak):
            raise RuntimeError(
                f'HBM gate exceeded at {tag}: {max_peak} bytes >= '
                f'{HBM_GATE_BYTES} bytes')
        return row

    note_stage('after_load')
    chunk_dir = args.output / 'tpu_logits'
    chunk_dir.mkdir(parents=True, exist_ok=True)

    with jax.default_matmul_precision('highest'):
        prefill_jit = jax.jit(
            lambda p, x: prefill_hidden_cached(
                p, x, G, capacity, jnp.float32),
            out_shardings=repl)
        ids_device = jax.device_put(jnp.asarray(ids), repl)
        prefill = budget.compile(
            'prefill_4096_hidden_cache',
            lambda: prefill_jit.lower(params, ids_device))
        started = time.monotonic()
        hidden, cache = prefill(params, ids_device)
        hidden.block_until_ready()
        report['prefill'] = {'seconds': time.monotonic() - started,
                             'hidden_shape': list(hidden.shape),
                             'hidden_dtype': str(hidden.dtype)}
        save()
        note_stage('after_prefill')
        print('FOURK_PREFILL', json.dumps(report['prefill']), flush=True)

        hidden_host = np.asarray(jax.device_get(hidden), dtype=np.float32)
        del hidden
        np.save(args.output / 'hidden_4096.npy', hidden_host)

        assert LENGTH % CHUNK == 0
        project_jit = jax.jit(lambda h, w: h @ w)
        first_piece = jax.device_put(jnp.asarray(hidden_host[:, :CHUNK, :]), repl)
        project_fn = budget.compile(
            f'lm_head_chunk_{CHUNK}',
            lambda: project_jit.lower(first_piece, params['lm_head']))
        del first_piece
        starts = list(range(0, LENGTH, CHUNK))
        last_chunk = None
        chunk_rows = []
        for start in starts:
            end = start + CHUNK
            piece = jax.device_put(jnp.asarray(hidden_host[:, start:end, :]), repl)
            began = time.monotonic()
            logits = project_fn(piece, params['lm_head'])
            logits.block_until_ready()
            values = np.asarray(jax.device_get(logits), dtype=np.float32)
            del logits
            assert values.shape == (1, end - start, VOCAB)
            values = values[0]
            target = chunk_dir / f'logits_{start:04d}_{end:04d}.npy'
            np.save(target, values)
            row = {'start': start, 'end': end, 'file': target.name,
                   'shape': list(values.shape), 'seconds': time.monotonic() - began}
            chunk_rows.append(row)
            report['chunks'] = chunk_rows
            save()
            note_stage(f'after_lm_head_chunk_{start}')
            print('FOURK_CHUNK', json.dumps(row), flush=True)
            last_chunk = values
        report['chunk_count'] = len(chunk_rows)
        save()
        del hidden_host

    traces = []

    def decode_body(p, token, pos, carried):
        traces.append(1)
        return DEC.decode_step(p, token, pos, carried, G, compute_dtype=jnp.float32)

    token = jnp.asarray([[int(np.argmax(last_chunk[-1]))]], jnp.int32)
    pos = jnp.asarray(LENGTH, jnp.int32)
    token, pos, cache = GEN.prepare_decode_inputs(token, pos, cache, repl)
    step_jit = jax.jit(decode_body, out_shardings=repl)
    step = budget.compile(
        'decode_step_capacity_4128',
        lambda: step_jit.lower(params, token, pos, cache))

    decode_times = []
    for offset in range(pin['decode_steps']):
        began = time.monotonic()
        logits, cache = step(params, token, pos, cache)
        logits.block_until_ready()
        decode_times.append(time.monotonic() - began)
        token = jnp.argmax(logits[:, -1, :], axis=-1).astype(jnp.int32)[:, None]
        pos = jnp.asarray(LENGTH + offset + 1, jnp.int32)
        token, pos, cache = GEN.prepare_decode_inputs(token, pos, cache, repl)
        note_stage(f'after_decode_step_{offset}')
    if len(decode_times) != DECODE_STEPS:
        raise RuntimeError(
            f'expected {DECODE_STEPS} decode steps, got {len(decode_times)}')
    final_snapshot, final_rows, final_peaks = validated_snapshot()
    final_max = max(final_peaks)
    report['decode'] = {'steps': pin['decode_steps'], 'seconds': decode_times,
                        'trace_count': len(traces),
                        'expected_trace_count': pin['expected_decode_traces']}
    report['final_hbm'] = {
        'peak_hbm_bytes': final_max, 'peak_hbm_gb': final_max / 1e9,
        'device_peaks': [
            {'id': row['id'], 'peak_bytes_in_use': row['peak_bytes_in_use']}
            for row in final_rows],
        'memory': final_snapshot}
    compile_labels = [row.get('label') for row in report['compiles']]
    if tuple(compile_labels) != EXPECTED_COMPILES:
        raise RuntimeError(f'compile records mismatch: {compile_labels}')
    report['gates']['decode_trace_pass'] = len(traces) == EXPECTED_DECODE_TRACES
    report['gates']['hbm_pass'] = hbm_gate_passes(final_max)
    report['gates']['compile_pass'] = all(
        row['seconds'] <= COMPILE_BUDGET_S for row in report['compiles'])
    save()
    print('FOURK_DECODE', json.dumps(report['decode']), flush=True)
    assert report['gates']['decode_trace_pass'], 'decode retraced'
    report['status'] = 'MEASUREMENTS_COMPLETE'
    save()
    print('FOURK_DONE', report['status'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    report = {'status': 'STARTING',
              'started_at_utc': datetime.now(timezone.utc).isoformat(),
              'prepared_not_executed': True}

    def save():
        report['elapsed_s'] = time.monotonic() - started
        target = args.output / 'run_4k_tpu_report.json'
        temp = target.with_suffix('.tmp')
        temp.write_text(json.dumps(report, indent=2), encoding='utf8')
        temp.replace(target)

    try:
        main(args, report, save)
    except Exception as error:
        report.update(status='ERROR', error_type=type(error).__name__, error=str(error))
        save()
        raise
