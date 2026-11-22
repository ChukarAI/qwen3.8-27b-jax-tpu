"""4K FP32 reference harness — PREPARED, NOT EXECUTED.

Runs the official Hugging Face Qwen3_5 modules with BF16 checkpoint weights
cast to FP32, TF32 disabled, using the same pinned 4096-token IDs as the TPU
harness. The reference loop mirrors m32_streamed_ref.StreamedQwen35Ref.forward
through the final norm, then applies lm_head in 256-position chunks so the
4.07 GB all-position logits tensor is never device-resident.

Requires CPU with >=32 GB host RAM or a GPU with >=24 GB. A 16 GB T4 is not
sufficient for 4K FP32 eager attention plus resident embed/lm_head.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys
import time

from harness_contract import CHUNK, LENGTH, VOCAB

HERE = Path(__file__).resolve().parent
REFERENCE_BUNDLE_DIR = HERE / 'reference_bundle'
REFERENCE_FILES = {
    'm32_streamed_ref.py':
        'd0108c41dfde5c77aeedf9296eaa6d929c2a4ca979b540f8657a088116dba3ca',
    'reference_sequence.py':
        'e5b5eacc53c6b2d8d5c9799f9f5d22629ce8502f345a693ab53c6fd4c35f27d2',
    'source_manifest.json':
        'b0743def8dd01e5673822898aa3e1421ff77da1f71cfcbe6409d260f857067f7',
}
REFERENCE_MODULES = ('m32_streamed_ref.py', 'reference_sequence.py')
REQUIRED_MODULES = ('torch', 'transformers', 'safetensors')
PINNED_VERSIONS = {'torch': '2.10.0', 'transformers': '5.16.1'}
ALLOWED_IMPORT_ROOTS = frozenset({
    'contextlib', 'gc', 'json', 'os', 'time', 'types',
    'torch', 'transformers', 'safetensors'})


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


class ReferenceBundleError(RuntimeError):
    pass


def scan_imports(path):
    import ast
    tree = ast.parse(Path(path).read_text(encoding='utf8'), filename=str(path))
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split('.')[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split('.')[0])
    return roots


def verify_reference_bundle(directory, expected_hashes):
    directory = Path(directory)
    if not directory.is_dir():
        raise ReferenceBundleError(f'reference bundle missing: {directory}')
    for name, expected in expected_hashes.items():
        path = directory / name
        if not path.is_file():
            raise ReferenceBundleError(f'reference bundle missing file: {name}')
        actual = sha256(path.read_bytes())
        if actual != expected:
            raise ReferenceBundleError(
                f'reference hash mismatch for {name}: {actual} != {expected}')
    manifest = load_json(directory / 'source_manifest.json')
    payload = manifest.get('payload_hashes')
    if not isinstance(payload, dict):
        raise ReferenceBundleError('source manifest payload_hashes missing')
    for name in REFERENCE_MODULES:
        if payload.get(name) != expected_hashes[name]:
            raise ReferenceBundleError(
                f'source manifest hash disagrees for {name}')
        unexpected = scan_imports(directory / name) - ALLOWED_IMPORT_ROOTS
        if unexpected:
            raise ReferenceBundleError(
                f'{name} imports non-allowlisted modules: {sorted(unexpected)}')
    return dict(expected_hashes)


def verify_dependencies(find_spec=importlib.util.find_spec):
    missing = [name for name in REQUIRED_MODULES if find_spec(name) is None]
    if missing:
        raise ReferenceBundleError(
            f'missing reference dependencies: {", ".join(missing)}')


def verify_dependency_versions(version_fn=importlib.metadata.version):
    for name, expected in PINNED_VERSIONS.items():
        try:
            actual = version_fn(name)
        except Exception as error:
            raise ReferenceBundleError(
                f'cannot read {name} version: {type(error).__name__}') from error
        if name == 'torch':
            if not actual.startswith(expected):
                raise ReferenceBundleError(
                    f'torch version {actual} does not start with {expected}')
        elif actual != expected:
            raise ReferenceBundleError(
                f'{name} version {actual} != pinned {expected}')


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


def rss_gb():
    try:
        with open('/proc/self/status') as handle:
            for line in handle:
                if line.startswith('VmRSS:'):
                    return int(line.split()[1]) / 1e6
    except Exception:
        pass
    return -1.0


def peak_rss_gb():
    try:
        with open('/proc/self/status') as handle:
            for line in handle:
                if line.startswith('VmHWM:'):
                    return int(line.split()[1]) / 1e6
    except Exception:
        pass
    return -1.0


def forward_hidden(ref, input_ids):
    """Mirror StreamedQwen35Ref.forward through final_norm (no lm_head)."""
    import torch
    from transformers.masking_utils import (
        create_causal_mask, create_recurrent_attention_mask)

    hs = ref.embed(input_ids)
    _, sequence_length, _ = hs.shape
    position_ids = torch.arange(sequence_length, device=hs.device).unsqueeze(0)
    position_embeddings = ref.rotary(hs, position_ids)
    full_mask = create_causal_mask(
        config=ref.config, inputs_embeds=hs, attention_mask=None,
        past_key_values=None, position_ids=position_ids)
    recurrent_mask = create_recurrent_attention_mask(
        config=ref.config, inputs_embeds=hs, attention_mask=None,
        past_key_values=None, position_ids=position_ids)
    for i in range(ref.config.num_hidden_layers):
        module = ref._get_layer_module(i)
        ref._load_layer_into_module(i, module)
        mask = full_mask if ref.config.layer_types[i] == 'full_attention' else recurrent_mask
        output = module(
            hs, position_embeddings=position_embeddings, attention_mask=mask,
            position_ids=position_ids, past_key_values=None, use_cache=False)
        hs = output[0] if isinstance(output, tuple) else output
        ref._release_layer(module)
        del module
        if i % 8 == 0 or i == ref.config.num_hidden_layers - 1:
            print(f'FOURK_REF_LAYER {i} rss_gb={rss_gb():.2f}', flush=True)
    return ref.final_norm(hs)


def main(args, report, save):
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download

    verify_reference_bundle(args.reference_code, REFERENCE_FILES)
    verify_dependencies()
    verify_dependency_versions()
    sys.path.insert(0, str(args.reference_code))
    from m32_streamed_ref import StreamedQwen35Ref
    from reference_sequence import device_reference

    pin = load_json(HERE / 'pinned_4k_inputs.json')
    latest = HERE.parent / 'latest'
    ids = build_ids(latest, pin)

    assert torch.__version__.startswith('2.10.0')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    if args.backend == 'cuda':
        assert torch.cuda.is_available()

    report.update(
        model_id=pin['model_id'], revision=pin['revision'],
        reference=pin['reference'],
        reference_provenance='PARTIAL_MANIFEST_PINNED',
        reference_bundle_hashes=REFERENCE_FILES,
        input={'length': LENGTH, 'batch': pin['batch'], 'ids_sha256': sha256(ids.tobytes())},
        tokenizer_hashes=pin['tokenizer_hashes'],
        environment={'torch': torch.__version__, 'python': sys.version,
                     'backend': args.backend, 'tf32': False,
                     'device': (torch.cuda.get_device_name(0)
                                if args.backend == 'cuda' else 'cpu')})
    save()

    dest = snapshot_download(
        pin['model_id'], revision=pin['revision'], local_dir='/tmp/4k_weights',
        max_workers=4, allow_patterns=['*.safetensors', '*.json', '*.txt', '*.jinja'])
    verify_tokenizer(dest, pin)
    index = Path(dest) / 'model.safetensors.index.json'
    checkpoint = load_json(latest / 'checkpoint.json')
    assert sha256(index.read_bytes()) == checkpoint['index_sha256']
    assert sha256((Path(dest) / 'config.json').read_bytes()) == checkpoint['config_sha256']
    assert sha256((Path(dest) / 'generation_config.json').read_bytes()) == sha256(
        (latest / 'generation_config.json').read_bytes())

    ref = StreamedQwen35Ref(dest, str(index), verbose=True)
    ref.eval()
    ids_device = torch.from_numpy(ids.astype(np.int64))
    output_dir = args.output / 'reference_logits'
    output_dir.mkdir(parents=True, exist_ok=True)
    chunk_rows = []

    with torch.no_grad(), device_reference(ref, args.backend, torch.float32):
        device = torch.device(args.backend)
        started = time.monotonic()
        hidden = forward_hidden(ref, ids_device.to(device))
        report['reference_forward'] = {'seconds': time.monotonic() - started,
                                       'hidden_shape': list(hidden.shape),
                                       'hidden_dtype': str(hidden.dtype)}
        save()
        assert tuple(hidden.shape) == (1, LENGTH, 5120)
        np.save(args.output / 'reference_hidden_4096.npy',
                hidden.detach().float().cpu().numpy().astype(np.float32))

        for start in range(0, LENGTH, CHUNK):
            end = start + CHUNK
            began = time.monotonic()
            logits = ref.lm_head(hidden[:, start:end, :])
            values = logits.detach().float().cpu().numpy()[0]
            del logits
            assert values.shape == (end - start, VOCAB)
            target = output_dir / f'logits_{start:04d}_{end:04d}.npy'
            np.save(target, values.astype(np.float32))
            row = {'start': start, 'end': end, 'file': target.name,
                   'shape': list(values.shape), 'seconds': time.monotonic() - began,
                   'host_rss_gb': rss_gb()}
            if args.backend == 'cuda':
                row['cuda_allocated_gb'] = torch.cuda.memory_allocated() / 1e9
                row['cuda_peak_gb'] = torch.cuda.max_memory_allocated() / 1e9
            chunk_rows.append(row)
            report['chunks'] = chunk_rows
            save()
            print('FOURK_REF_CHUNK', json.dumps(row), flush=True)
        del hidden
        if args.backend == 'cuda':
            torch.cuda.empty_cache()

    report['host_rss_peak_gb'] = peak_rss_gb()
    report['chunk_count'] = len(chunk_rows)
    report['status'] = 'MEASUREMENTS_COMPLETE'
    save()
    print('FOURK_REF_DONE', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--backend', default='cpu', choices=['cpu', 'cuda'])
    parser.add_argument('--reference-code', type=Path, default=REFERENCE_BUNDLE_DIR)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    report = {'status': 'STARTING',
              'started_at_utc': datetime.now(timezone.utc).isoformat(),
              'prepared_not_executed': True}

    def save():
        report['elapsed_s'] = time.monotonic() - started
        target = args.output / 'run_4k_reference_report.json'
        temp = target.with_suffix('.tmp')
        temp.write_text(json.dumps(report, indent=2), encoding='utf8')
        temp.replace(target)

    try:
        main(args, report, save)
    except Exception as error:
        report.update(status='ERROR', error_type=type(error).__name__, error=str(error))
        save()
        raise
