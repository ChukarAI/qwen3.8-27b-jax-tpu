"""Synthetic tests for the 4K harness contract and fail-closed gates.

These tests never import JAX, initialize TPU devices, load model weights, or
allocate hardware. All telemetry and report records are synthetic.
"""
import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HARNESS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HARNESS))

import compare_4k as CMP
import harness_contract as CONTRACT
import run_4k_reference as REF
import run_4k_tpu as TPU

PIN = {
    'model_id': 'Qwen/Qwen3.8-27B',
    'revision': '1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0',
    'ids_sha256':
        'f725f2ebd38af563156825beaa89d8f25f5610245b867949ee95d7d40c46ab52',
    'decode_steps': 8,
    'expected_decode_traces': 1,
    'reference': {
        'framework':
            'official Hugging Face Qwen3_5 modules via StreamedQwen35Ref',
        'dtype': 'float32',
        'tf32': False,
        'weights': 'BF16 checkpoint cast to FP32',
    },
}


def make_snapshot(peaks=None, ids=None, drop_peak=(), stats_none=(),
                  duplicate_id=False):
    if peaks is None:
        peaks = [1_000_000] * CONTRACT.EXPECTED_DEVICES
    if ids is None:
        ids = list(range(len(peaks)))
    devices = []
    for index, (device_id, peak) in enumerate(zip(ids, peaks)):
        stats = (None if index in stats_none
                 else {'peak_bytes_in_use': peak, 'bytes_in_use': peak})
        if index in drop_peak and stats is not None:
            del stats['peak_bytes_in_use']
        devices.append({'id': device_id, 'kind': 'tpu',
                        'memory_stats': stats})
    if duplicate_id:
        devices[1]['id'] = devices[0]['id']
    return {'devices': devices}


def stage_row(tag, peak=1_000_000, devices=8):
    return {
        'tag': tag,
        'peak_hbm_bytes': peak,
        'peak_hbm_gb': peak / 1e9,
        'device_peaks': [
            {'id': index, 'peak_bytes_in_use': peak}
            for index in range(devices)],
    }


def make_tpu_report(peak=1_000_000, stages=None, compiles=None):
    if stages is None:
        stages = [stage_row(tag, peak) for tag in CONTRACT.EXPECTED_STAGES]
    if compiles is None:
        compiles = [{'label': label, 'seconds': 10.0}
                    for label in CONTRACT.EXPECTED_COMPILES]
    return {
        'model_id': PIN['model_id'],
        'revision': PIN['revision'],
        'status': 'MEASUREMENTS_COMPLETE',
        'input': {'ids_sha256': PIN['ids_sha256']},
        'stages': stages,
        'compiles': compiles,
        'decode': {'steps': CONTRACT.DECODE_STEPS,
                   'seconds': [0.1] * CONTRACT.DECODE_STEPS,
                   'trace_count': CONTRACT.EXPECTED_DECODE_TRACES},
        'gates': {'hbm_pass': True, 'decode_trace_pass': True,
                  'compile_pass': True},
        'final_hbm': stage_row('final', peak),
    }


def make_reference_report():
    return {
        'model_id': PIN['model_id'],
        'revision': PIN['revision'],
        'status': 'MEASUREMENTS_COMPLETE',
        'input': {'ids_sha256': PIN['ids_sha256']},
        'reference': PIN['reference'],
        'reference_provenance': 'PARTIAL_MANIFEST_PINNED',
    }


def valid_metrics():
    return {
        'abs_error_sum': 1.0,
        'ref_abs_sum': 100.0,
        'max_abs_error': 0.01,
        'tpu_sq_sum': 100.0,
        'ref_sq_sum': 100.0,
        'dot': 99.0,
        'top1_match': CONTRACT.LENGTH,
        'top5_match': CONTRACT.LENGTH,
        'positions': CONTRACT.LENGTH,
        'mrel': 0.01,
        'cosine': 0.99,
    }


class ContractTests(unittest.TestCase):
    def test_expected_record_counts(self):
        self.assertEqual(len(CONTRACT.EXPECTED_STAGES), 26)
        self.assertEqual(len(CONTRACT.EXPECTED_COMPILES), 3)
        self.assertEqual(len(set(CONTRACT.EXPECTED_STAGES)),
                         len(CONTRACT.EXPECTED_STAGES))
        self.assertEqual(len(set(CONTRACT.EXPECTED_COMPILES)),
                         len(CONTRACT.EXPECTED_COMPILES))

    def test_hbm_threshold_is_decimal_bytes(self):
        self.assertEqual(CONTRACT.HBM_GATE_BYTES, 15_500_000_000)
        self.assertEqual(CONTRACT.HBM_GATE_LABEL,
                         '15.5 GB (15_500_000_000 bytes)')

    def test_no_default_zero_in_tpu_source(self):
        source = (HARNESS / 'run_4k_tpu.py').read_text(encoding='utf8')
        self.assertNotIn("peak_bytes_in_use', 0", source)
        self.assertNotIn('HBM_GATE_GB', source)

    def test_no_empty_collection_or_negative_default_in_compare_source(self):
        source = (HARNESS / 'compare_4k.py').read_text(encoding='utf8')
        self.assertNotIn('all([])', source)
        self.assertNotIn('else -1.0', source)
        self.assertNotIn("get('stages', [])", source)


class ReferenceBundleTests(unittest.TestCase):
    def setUp(self):
        self.temp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.temp)
        for name in REF.REFERENCE_FILES:
            shutil.copy2(HARNESS / 'reference_bundle' / name,
                         self.temp / name)

    def test_correct_hashes_pass(self):
        REF.verify_reference_bundle(self.temp, REF.REFERENCE_FILES)

    def test_incorrect_hash_fails(self):
        path = self.temp / 'm32_streamed_ref.py'
        path.write_bytes(path.read_bytes() + b'\n')
        with self.assertRaises(REF.ReferenceBundleError):
            REF.verify_reference_bundle(self.temp, REF.REFERENCE_FILES)

    def test_missing_file_fails(self):
        (self.temp / 'reference_sequence.py').unlink()
        with self.assertRaises(REF.ReferenceBundleError):
            REF.verify_reference_bundle(self.temp, REF.REFERENCE_FILES)

    def test_missing_source_manifest_fails(self):
        (self.temp / 'source_manifest.json').unlink()
        with self.assertRaises(REF.ReferenceBundleError):
            REF.verify_reference_bundle(self.temp, REF.REFERENCE_FILES)

    def test_wrong_expected_hash_fails(self):
        expected = dict(REF.REFERENCE_FILES)
        expected['m32_streamed_ref.py'] = '0' * 64
        with self.assertRaises(REF.ReferenceBundleError):
            REF.verify_reference_bundle(self.temp, expected)

    def test_source_manifest_disagreement_fails(self):
        manifest_path = self.temp / 'source_manifest.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf8'))
        manifest['payload_hashes']['m32_streamed_ref.py'] = '0' * 64
        raw = json.dumps(manifest).encode('utf8')
        manifest_path.write_bytes(raw)
        expected = dict(REF.REFERENCE_FILES)
        expected['source_manifest.json'] = hashlib.sha256(raw).hexdigest()
        with self.assertRaises(REF.ReferenceBundleError):
            REF.verify_reference_bundle(self.temp, expected)

    def test_missing_transitive_dependency_fails(self):
        def find_spec(name):
            return None if name == 'safetensors' else object()
        with self.assertRaises(REF.ReferenceBundleError):
            REF.verify_dependencies(find_spec=find_spec)

    def test_dependency_versions_are_pinned(self):
        versions = {'torch': '2.10.0+cu128', 'transformers': '5.16.1'}
        REF.verify_dependency_versions(version_fn=versions.__getitem__)
        bad = dict(versions)
        bad['transformers'] = '5.16.0'
        with self.assertRaises(REF.ReferenceBundleError):
            REF.verify_dependency_versions(version_fn=bad.__getitem__)

    def test_bundle_imports_are_allowlisted(self):
        for name in REF.REFERENCE_MODULES:
            roots = REF.scan_imports(self.temp / name)
            self.assertEqual(roots - REF.ALLOWED_IMPORT_ROOTS, set())

    def test_synthetic_local_import_is_rejected(self):
        path = self.temp / 'bad_module.py'
        path.write_text('import project_local_helper\n', encoding='utf8')
        self.assertIn('project_local_helper',
                      REF.scan_imports(path) - REF.ALLOWED_IMPORT_ROOTS)

    def test_bundle_manifest_matches_files(self):
        manifest = json.loads(
            (HARNESS / 'reference_bundle' / 'bundle_manifest.json')
            .read_text(encoding='utf8'))
        for name, record in manifest['files'].items():
            actual = REF.sha256(
                (HARNESS / 'reference_bundle' / name).read_bytes())
            self.assertEqual(actual, record['sha256'])
        self.assertEqual(manifest['source_manifest']['sha256'],
                         REF.REFERENCE_FILES['source_manifest.json'])
        self.assertFalse(manifest['origin_commit_available'])


class HbmTelemetryTests(unittest.TestCase):
    def test_eight_valid_devices(self):
        rows = TPU.validate_memory_snapshot(make_snapshot())
        self.assertEqual(len(rows), CONTRACT.EXPECTED_DEVICES)
        self.assertEqual([row['peak_bytes_in_use'] for row in rows],
                         [1_000_000] * CONTRACT.EXPECTED_DEVICES)

    def test_one_missing_device_fails(self):
        with self.assertRaises(TPU.HarnessTelemetryError):
            TPU.validate_memory_snapshot(
                make_snapshot(peaks=[1_000_000] * 7))

    def test_missing_peak_bytes_fails(self):
        with self.assertRaises(TPU.HarnessTelemetryError):
            TPU.validate_memory_snapshot(make_snapshot(drop_peak=(0,)))

    def test_none_memory_stats_fails(self):
        with self.assertRaises(TPU.HarnessTelemetryError):
            TPU.validate_memory_snapshot(make_snapshot(stats_none=(0,)))

    def test_negative_peak_fails(self):
        peaks = [1_000_000] * CONTRACT.EXPECTED_DEVICES
        peaks[0] = -1
        with self.assertRaises(TPU.HarnessTelemetryError):
            TPU.validate_memory_snapshot(make_snapshot(peaks=peaks))

    def test_float_peak_fails(self):
        peaks = [1_000_000] * CONTRACT.EXPECTED_DEVICES
        peaks[0] = 1.0
        with self.assertRaises(TPU.HarnessTelemetryError):
            TPU.validate_memory_snapshot(make_snapshot(peaks=peaks))

    def test_bool_peak_fails(self):
        peaks = [1_000_000] * CONTRACT.EXPECTED_DEVICES
        peaks[0] = True
        with self.assertRaises(TPU.HarnessTelemetryError):
            TPU.validate_memory_snapshot(make_snapshot(peaks=peaks))

    def test_duplicate_device_id_fails(self):
        with self.assertRaises(TPU.HarnessTelemetryError):
            TPU.validate_memory_snapshot(
                make_snapshot(duplicate_id=True))

    def test_exactly_at_threshold_fails(self):
        self.assertFalse(TPU.hbm_gate_passes(CONTRACT.HBM_GATE_BYTES))

    def test_below_threshold_passes(self):
        self.assertTrue(TPU.hbm_gate_passes(CONTRACT.HBM_GATE_BYTES - 1))

    def test_above_threshold_fails(self):
        self.assertFalse(TPU.hbm_gate_passes(CONTRACT.HBM_GATE_BYTES + 1))


class ComparisonGateTests(unittest.TestCase):
    def test_exact_stage_set_passes(self):
        result = CMP.validate_tpu_report(make_tpu_report(), PIN)
        self.assertTrue(result['hbm_pass'])
        self.assertTrue(result['decode_trace_pass'])
        self.assertTrue(result['compile_pass'])

    def test_empty_stages_fails(self):
        with self.assertRaises(CMP.HarnessValidationError):
            CMP.validate_tpu_report(make_tpu_report(stages=[]), PIN)

    def test_missing_stage_fails(self):
        report = make_tpu_report()
        report['stages'].pop(0)
        with self.assertRaises(CMP.HarnessValidationError):
            CMP.validate_tpu_report(report, PIN)

    def test_duplicate_stage_fails(self):
        report = make_tpu_report()
        report['stages'][1] = dict(report['stages'][0])
        with self.assertRaises(CMP.HarnessValidationError):
            CMP.validate_tpu_report(report, PIN)

    def test_unexpected_stage_fails(self):
        report = make_tpu_report()
        report['stages'][0] = stage_row('after_unexpected')
        with self.assertRaises(CMP.HarnessValidationError):
            CMP.validate_tpu_report(report, PIN)

    def test_exact_compile_set_passes(self):
        result = CMP.validate_tpu_report(make_tpu_report(), PIN)
        self.assertEqual(len(result['compile_seconds']),
                         len(CONTRACT.EXPECTED_COMPILES))

    def test_empty_compiles_fails(self):
        with self.assertRaises(CMP.HarnessValidationError):
            CMP.validate_tpu_report(make_tpu_report(compiles=[]), PIN)

    def test_missing_compile_fails(self):
        report = make_tpu_report()
        report['compiles'].pop(1)
        with self.assertRaises(CMP.HarnessValidationError):
            CMP.validate_tpu_report(report, PIN)

    def test_duplicate_compile_fails(self):
        report = make_tpu_report()
        report['compiles'][1] = dict(report['compiles'][0])
        with self.assertRaises(CMP.HarnessValidationError):
            CMP.validate_tpu_report(report, PIN)

    def test_incomplete_device_telemetry_fails(self):
        report = make_tpu_report()
        report['stages'][0] = stage_row(report['stages'][0]['tag'], devices=7)
        with self.assertRaises(CMP.HarnessValidationError):
            CMP.validate_tpu_report(report, PIN)

    def test_stage_peak_mismatch_fails(self):
        report = make_tpu_report()
        report['stages'][0]['peak_hbm_bytes'] += 1
        with self.assertRaises(CMP.HarnessValidationError):
            CMP.validate_tpu_report(report, PIN)

    def test_missing_final_hbm_fails(self):
        report = make_tpu_report()
        del report['final_hbm']
        with self.assertRaises(CMP.HarnessValidationError):
            CMP.validate_tpu_report(report, PIN)

    def test_exactly_at_threshold_does_not_pass(self):
        result = CMP.validate_tpu_report(
            make_tpu_report(peak=CONTRACT.HBM_GATE_BYTES), PIN)
        self.assertFalse(result['hbm_pass'])

    def test_reference_report_passes(self):
        CMP.validate_reference_report(make_reference_report(), PIN)

    def test_reference_provenance_required(self):
        report = make_reference_report()
        del report['reference_provenance']
        with self.assertRaises(CMP.HarnessValidationError):
            CMP.validate_reference_report(report, PIN)

    def test_missing_metrics_fails(self):
        for key in ('mrel', 'cosine', 'top1_match', 'top5_match'):
            metrics = valid_metrics()
            del metrics[key]
            with self.assertRaises(CMP.HarnessValidationError, msg=key):
                CMP.validate_metrics(metrics)

    def test_empty_metrics_fails(self):
        with self.assertRaises(CMP.HarnessValidationError):
            CMP.validate_metrics({})

    def test_wrong_position_count_fails(self):
        metrics = valid_metrics()
        metrics['positions'] = CONTRACT.LENGTH - 1
        with self.assertRaises(CMP.HarnessValidationError):
            CMP.validate_metrics(metrics)

    def test_top1_above_positions_fails(self):
        metrics = valid_metrics()
        metrics['top1_match'] = CONTRACT.LENGTH + 1
        with self.assertRaises(CMP.HarnessValidationError):
            CMP.validate_metrics(metrics)

    def test_inconsistent_mrel_fails(self):
        metrics = valid_metrics()
        metrics['mrel'] = 0.5
        with self.assertRaises(CMP.HarnessValidationError):
            CMP.validate_metrics(metrics)


if __name__ == '__main__':
    unittest.main()
