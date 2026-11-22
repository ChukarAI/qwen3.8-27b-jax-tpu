"""4K logits comparison — fail-closed gates.

Streams matching TPU and reference chunks, computes complete-logits metrics in
float64 accumulators, validates the exact TPU report record sets, and applies
the parity, HBM, compile, and decode-trace gates. Chunk files are float32
arrays of shape (rows, 248320).

Missing, duplicate, unexpected, or malformed evidence fails. There is no
empty-collection pass path and no default peak-HBM value.

Usage:
  python compare_4k.py --tpu-run RUN_DIR --reference-run RUN_DIR --output OUT.json
"""
import argparse
from collections.abc import Mapping
from datetime import datetime, timezone
import json
import math
import numbers
from pathlib import Path
import sys

from harness_contract import (
    CHUNK, COMPILE_BUDGET_S, DECODE_STEPS, EXPECTED_COMPILES, EXPECTED_DEVICES,
    EXPECTED_DECODE_TRACES, EXPECTED_STAGES, HBM_GATE_BYTES, LENGTH, VOCAB)

HERE = Path(__file__).resolve().parent


class HarnessValidationError(RuntimeError):
    pass


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def expected_chunks():
    return [(start, start + CHUNK) for start in range(0, LENGTH, CHUNK)]


def _check(condition, message):
    if not condition:
        raise HarnessValidationError(message)


def _finite_number(value, label):
    _check(not isinstance(value, bool) and isinstance(value, numbers.Real),
           f'{label} must be numeric')
    value = float(value)
    _check(math.isfinite(value), f'{label} must be finite')
    return value


def _nonnegative_int(value, label):
    _check(not isinstance(value, bool) and isinstance(value, numbers.Integral),
           f'{label} must be an integer')
    value = int(value)
    _check(value >= 0, f'{label} must be nonnegative')
    return value


def verify_chunk_files(directory):
    directory = Path(directory)
    _check(directory.is_dir(), f'missing chunk directory: {directory}')
    expected = expected_chunks()
    rows = []
    for start, end in expected:
        name = f'logits_{start:04d}_{end:04d}.npy'
        path = directory / name
        _check(path.is_file(), f'missing chunk {path}')
        rows.append((start, end, path))
    extra = sorted(set(p.name for p in directory.glob('logits_*.npy'))
                   - {f'logits_{s:04d}_{e:04d}.npy' for s, e in expected})
    _check(not extra, f'unexpected chunks: {extra}')
    return rows


def chunk_metrics(tpu, ref, metrics):
    import numpy as np
    _check(tpu.shape == ref.shape == (CHUNK, VOCAB),
           f'chunk shape mismatch: {tpu.shape} vs {ref.shape}')
    _check(np.isfinite(tpu).all() and np.isfinite(ref).all(),
           'non-finite logits')
    for offset in range(0, CHUNK, 64):
        a = tpu[offset:offset + 64].astype(np.float64)
        b = ref[offset:offset + 64].astype(np.float64)
        delta = np.abs(a - b)
        metrics['abs_error_sum'] += float(delta.sum())
        metrics['ref_abs_sum'] += float(np.abs(b).sum())
        metrics['max_abs_error'] = max(metrics['max_abs_error'], float(delta.max()))
        metrics['tpu_sq_sum'] += float(np.square(a).sum())
        metrics['ref_sq_sum'] += float(np.square(b).sum())
        metrics['dot'] += float((a * b).sum())
        top1_tpu = np.argmax(a, axis=-1)
        top1_ref = np.argmax(b, axis=-1)
        metrics['top1_match'] += int((top1_tpu == top1_ref).sum())
        metrics['positions'] += int(a.shape[0])
        top5_tpu = np.argpartition(a, -5, axis=-1)[:, -5:]
        top5_ref = np.argpartition(b, -5, axis=-1)[:, -5:]
        for row in range(a.shape[0]):
            metrics['top5_match'] += int(
                len(set(top5_tpu[row].tolist()) & set(top5_ref[row].tolist())) == 5)


def _validate_device_peaks(row, label):
    devices = row.get('device_peaks')
    _check(isinstance(devices, list),
           f'{label} device_peaks must be a list')
    _check(len(devices) == EXPECTED_DEVICES,
           f'{label} device_peaks must contain {EXPECTED_DEVICES} devices,'
           f' got {len(devices)}')
    peaks = []
    seen = set()
    for index, device in enumerate(devices):
        _check(isinstance(device, Mapping),
               f'{label} device_peaks[{index}] must be a mapping')
        device_id = _nonnegative_int(
            device.get('id'), f'{label} device_peaks[{index}].id')
        _check(device_id not in seen,
               f'{label} duplicate device id {device_id}')
        seen.add(device_id)
        peaks.append(_nonnegative_int(
            device.get('peak_bytes_in_use'),
            f'{label} device {device_id} peak_bytes_in_use'))
    return peaks


def validate_tpu_report(tpu_report, pin):
    _check(isinstance(tpu_report, Mapping), 'TPU report must be a mapping')
    for key in ('model_id', 'revision', 'status', 'input', 'stages',
                'compiles', 'decode', 'gates', 'final_hbm'):
        _check(key in tpu_report, f'TPU report missing {key}')
    _check(tpu_report['model_id'] == pin['model_id'],
           'TPU report model_id mismatch')
    _check(tpu_report['revision'] == pin['revision'],
           'TPU report revision mismatch')
    _check(tpu_report['status'] == 'MEASUREMENTS_COMPLETE',
           'TPU report status is not MEASUREMENTS_COMPLETE')
    _check(isinstance(tpu_report['input'], Mapping)
           and tpu_report['input'].get('ids_sha256') == pin['ids_sha256'],
           'TPU report input hash mismatch')

    _check(pin['decode_steps'] == DECODE_STEPS,
           'pinned decode steps disagree with harness contract')
    _check(pin['expected_decode_traces'] == EXPECTED_DECODE_TRACES,
           'pinned decode traces disagree with harness contract')

    stages = tpu_report['stages']
    _check(isinstance(stages, list), 'TPU report stages must be a list')
    _check(len(stages) == len(EXPECTED_STAGES),
           f'expected {len(EXPECTED_STAGES)} stages, got {len(stages)}')
    stage_labels = []
    stage_peaks = []
    for index, row in enumerate(stages):
        _check(isinstance(row, Mapping), f'stage[{index}] must be a mapping')
        label = row.get('tag')
        _check(isinstance(label, str) and label,
               f'stage[{index}] missing tag')
        stage_labels.append(label)
        peak = _nonnegative_int(
            row.get('peak_hbm_bytes'), f'stage {label} peak_hbm_bytes')
        device_peaks = _validate_device_peaks(row, f'stage {label}')
        _check(peak == max(device_peaks),
               f'stage {label} peak_hbm_bytes {peak} != max device peak '
               f'{max(device_peaks)}')
        stage_peaks.append(peak)
    _check(len(set(stage_labels)) == len(stage_labels),
           'duplicate stage identifiers')
    _check(tuple(stage_labels) == EXPECTED_STAGES,
           f'stage identifiers mismatch: {stage_labels}')

    final_hbm = tpu_report['final_hbm']
    _check(isinstance(final_hbm, Mapping), 'final_hbm must be a mapping')
    final_peak = _nonnegative_int(
        final_hbm.get('peak_hbm_bytes'), 'final_hbm peak_hbm_bytes')
    final_device_peaks = _validate_device_peaks(final_hbm, 'final_hbm')
    _check(final_peak == max(final_device_peaks),
           'final_hbm peak_hbm_bytes != max device peak')

    compiles = tpu_report['compiles']
    _check(isinstance(compiles, list), 'TPU report compiles must be a list')
    _check(len(compiles) == len(EXPECTED_COMPILES),
           f'expected {len(EXPECTED_COMPILES)} compiles, got {len(compiles)}')
    compile_labels = []
    compile_seconds = []
    for index, row in enumerate(compiles):
        _check(isinstance(row, Mapping), f'compile[{index}] must be a mapping')
        label = row.get('label')
        _check(isinstance(label, str) and label,
               f'compile[{index}] missing label')
        compile_labels.append(label)
        compile_seconds.append(_finite_number(
            row.get('seconds'), f'compile {label} seconds'))
    _check(len(set(compile_labels)) == len(compile_labels),
           'duplicate compile identifiers')
    _check(tuple(compile_labels) == EXPECTED_COMPILES,
           f'compile identifiers mismatch: {compile_labels}')

    decode = tpu_report['decode']
    _check(isinstance(decode, Mapping), 'TPU report decode must be a mapping')
    _check(decode.get('steps') == DECODE_STEPS,
           f'decode steps must be {DECODE_STEPS}, got {decode.get("steps")}')
    decode_seconds = decode.get('seconds')
    _check(isinstance(decode_seconds, list)
           and len(decode_seconds) == DECODE_STEPS,
           f'decode seconds must contain {DECODE_STEPS} entries')
    for index, value in enumerate(decode_seconds):
        _finite_number(value, f'decode seconds[{index}]')
    trace_count = _nonnegative_int(
        decode.get('trace_count'), 'decode trace_count')

    gates = tpu_report['gates']
    _check(isinstance(gates, Mapping), 'TPU report gates must be a mapping')
    for key in ('hbm_pass', 'decode_trace_pass', 'compile_pass'):
        _check(key in gates and isinstance(gates[key], bool),
               f'TPU report gates missing boolean {key}')

    all_peaks = stage_peaks + [final_peak]
    hbm_pass = (max(all_peaks) < HBM_GATE_BYTES
                and gates['hbm_pass'] is True)
    decode_trace_pass = (trace_count == EXPECTED_DECODE_TRACES
                         and gates['decode_trace_pass'] is True)
    compile_pass = (all(seconds <= COMPILE_BUDGET_S
                        for seconds in compile_seconds)
                    and gates['compile_pass'] is True)
    return {
        'peak_hbm_bytes': max(all_peaks),
        'trace_count': trace_count,
        'compile_seconds': compile_seconds,
        'hbm_pass': hbm_pass,
        'decode_trace_pass': decode_trace_pass,
        'compile_pass': compile_pass,
    }


def validate_reference_report(ref_report, pin):
    _check(isinstance(ref_report, Mapping), 'reference report must be a mapping')
    for key in ('model_id', 'revision', 'status', 'input', 'reference',
                'reference_provenance'):
        _check(key in ref_report, f'reference report missing {key}')
    _check(ref_report['model_id'] == pin['model_id'],
           'reference report model_id mismatch')
    _check(ref_report['revision'] == pin['revision'],
           'reference report revision mismatch')
    _check(ref_report['status'] == 'MEASUREMENTS_COMPLETE',
           'reference report status is not MEASUREMENTS_COMPLETE')
    _check(isinstance(ref_report['input'], Mapping)
           and ref_report['input'].get('ids_sha256') == pin['ids_sha256'],
           'reference report input hash mismatch')
    _check(ref_report['reference'] == pin['reference'],
           'reference report mode mismatch')
    _check(ref_report['reference_provenance'] == 'PARTIAL_MANIFEST_PINNED',
           'reference provenance is not PARTIAL_MANIFEST_PINNED')


REQUIRED_METRICS = (
    'abs_error_sum', 'ref_abs_sum', 'max_abs_error', 'tpu_sq_sum',
    'ref_sq_sum', 'dot', 'top1_match', 'top5_match', 'positions', 'mrel',
    'cosine')


def validate_metrics(metrics):
    _check(isinstance(metrics, Mapping), 'metrics must be a mapping')
    missing = [key for key in REQUIRED_METRICS if key not in metrics]
    _check(not missing, f'missing metric records: {missing}')
    for key in ('abs_error_sum', 'ref_abs_sum', 'max_abs_error', 'tpu_sq_sum',
                'ref_sq_sum', 'dot', 'mrel', 'cosine'):
        _finite_number(metrics[key], key)
    positions = _nonnegative_int(metrics['positions'], 'positions')
    top1_match = _nonnegative_int(metrics['top1_match'], 'top1_match')
    top5_match = _nonnegative_int(metrics['top5_match'], 'top5_match')
    _check(positions == LENGTH, f'positions {positions} != {LENGTH}')
    _check(top1_match <= positions, 'top1_match exceeds positions')
    _check(top5_match <= positions, 'top5_match exceeds positions')
    _check(metrics['ref_abs_sum'] > 0, 'ref_abs_sum must be positive')
    _check(metrics['tpu_sq_sum'] > 0, 'tpu_sq_sum must be positive')
    _check(metrics['ref_sq_sum'] > 0, 'ref_sq_sum must be positive')
    expected_mrel = metrics['abs_error_sum'] / metrics['ref_abs_sum']
    _check(abs(metrics['mrel'] - expected_mrel)
           <= 1e-9 * max(1.0, abs(expected_mrel)),
           'mrel inconsistent with accumulated sums')
    expected_cosine = metrics['dot'] / (
        math.sqrt(metrics['tpu_sq_sum']) * math.sqrt(metrics['ref_sq_sum']))
    _check(abs(metrics['cosine'] - expected_cosine) <= 1e-9,
           'cosine inconsistent with accumulated sums')
    return metrics


def _write_result(args, result):
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding='utf8')
    print(json.dumps(result, indent=2), flush=True)


def main(args):
    import numpy as np

    pin = load_json(HERE / 'pinned_4k_inputs.json')
    try:
        tpu_report = load_json(args.tpu_run / 'run_4k_tpu_report.json')
        ref_report = load_json(args.reference_run / 'run_4k_reference_report.json')
        validate_reference_report(ref_report, pin)
        tpu_validation = validate_tpu_report(tpu_report, pin)
        tpu_chunks = verify_chunk_files(args.tpu_run / 'tpu_logits')
        ref_chunks = verify_chunk_files(args.reference_run / 'reference_logits')
        metrics = {'abs_error_sum': 0.0, 'ref_abs_sum': 0.0,
                   'max_abs_error': 0.0, 'tpu_sq_sum': 0.0,
                   'ref_sq_sum': 0.0, 'dot': 0.0,
                   'top1_match': 0, 'top5_match': 0, 'positions': 0}
        for (ts, te, tpath), (rs, re, rpath) in zip(tpu_chunks, ref_chunks):
            _check((ts, te) == (rs, re), 'chunk range mismatch')
            tpu = np.load(tpath)
            ref = np.load(rpath)
            chunk_metrics(tpu, ref, metrics)
            del tpu, ref
        metrics['mrel'] = metrics['abs_error_sum'] / metrics['ref_abs_sum']
        metrics['cosine'] = metrics['dot'] / (
            math.sqrt(metrics['tpu_sq_sum']) * math.sqrt(metrics['ref_sq_sum']))
        validate_metrics(metrics)
    except Exception as error:
        result = {
            'status': 'FAIL', 'accepted': False,
            'generated_at_utc': datetime.now(timezone.utc).isoformat(),
            'model_id': pin.get('model_id'), 'revision': pin.get('revision'),
            'input': {'length': LENGTH, 'ids_sha256': pin.get('ids_sha256')},
            'error_type': type(error).__name__, 'error': str(error),
        }
        _write_result(args, result)
        return 1

    gates = pin['gates']
    result = {
        'status': 'STARTING',
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'model_id': pin['model_id'], 'revision': pin['revision'],
        'input': {'length': LENGTH, 'ids_sha256': pin['ids_sha256']},
        'metrics': metrics,
        'tpu': {
            'peak_hbm_bytes': tpu_validation['peak_hbm_bytes'],
            'peak_hbm_gb': tpu_validation['peak_hbm_bytes'] / 1e9,
            'decode_trace_count': tpu_validation['trace_count'],
            'compile_seconds': tpu_validation['compile_seconds'],
        },
        'gates': {
            'mrel_lt': gates['mrel_less_than'],
            'cosine_gt': gates['cosine_greater_than'],
            'mrel_pass': metrics['mrel'] < gates['mrel_less_than'],
            'cosine_pass': metrics['cosine'] > gates['cosine_greater_than'],
            'top1_pass': metrics['top1_match'] == LENGTH,
            'top5_pass': metrics['top5_match'] == LENGTH,
            'hbm_pass': tpu_validation['hbm_pass'],
            'decode_trace_pass': tpu_validation['decode_trace_pass'],
            'compile_pass': tpu_validation['compile_pass'],
        },
    }
    result['accepted'] = (
        result['gates']['mrel_pass']
        and result['gates']['cosine_pass']
        and result['gates']['top1_pass']
        and result['gates']['top5_pass']
        and result['gates']['hbm_pass']
        and result['gates']['decode_trace_pass']
        and result['gates']['compile_pass'])
    result['status'] = 'PASS' if result['accepted'] else 'FAIL'
    _write_result(args, result)
    return 0 if result['accepted'] else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tpu-run', type=Path, required=True)
    parser.add_argument('--reference-run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    sys.exit(main(args))
