"""Isolate actual SGLang post-load residency in fresh processes on one H200."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def reference_sources(root, reference, manifest, parent):
    """Temporarily install the attested parent in a disposable test container."""
    expected = {e['path']: e['candidate_sha256'] for e in parent['files']}
    replacements = {}
    for entry in manifest['files']:
        path = entry['path']
        if digest(root / path) != entry['candidate_sha256']:
            raise ValueError('Candidate source mismatch: ' + path)
        if path not in expected and entry['stock_sha256'] is None:
            continue  # Candidate-only module is unreachable in the parent.
        wanted = expected.get(path, entry['stock_sha256'])
        if digest(reference / path) != wanted:
            raise ValueError('Parent source mismatch: ' + path)
        replacements[path] = ((root / path).read_bytes(), (reference / path).read_bytes())
    try:
        for path, (_, content) in replacements.items():
            (root / path).write_bytes(content)
        yield
    finally:
        for path, (content, _) in replacements.items():
            (root / path).write_bytes(content)
        for entry in manifest['files']:
            if digest(root / entry['path']) != entry['candidate_sha256']:
                raise RuntimeError('Candidate restore failed: ' + entry['path'])


def snapshot_summary(snapshot):
    """Summarize stranded blocks without retaining a huge allocator trace."""
    histogram = {}
    inactive_in_live_segments = 0
    releasable = 0
    mixed_examples = []
    for segment in snapshot:
        blocks = segment['blocks']
        active = any(b['state'] != 'inactive' for b in blocks)
        if active and any(b['state'] == 'inactive' for b in blocks) and len(mixed_examples) < 12:
            mixed_examples.append({'total_size': sum(b['size'] for b in blocks),
                                   'blocks': [{'state': b['state'], 'size': b['size']} for b in blocks]})
        for block in blocks:
            if block['state'] == 'inactive':
                if active:
                    inactive_in_live_segments += block['size']
                    key = str(block['size'])
                    histogram[key] = histogram.get(key, 0) + 1
                else:
                    releasable += block['size']
    return {'segment_count': len(snapshot), 'inactive_in_live_segments_bytes': inactive_in_live_segments,
            'wholly_inactive_bytes': releasable, 'stranded_block_histogram_bytes': histogram,
            'mixed_segment_examples': mixed_examples}


def inventory(layers):
    import torch
    unique = {}
    categories = {}
    for layer in layers:
        groups = {'registered': list(layer.parameters()) + list(layer.buffers())}
        packed = getattr(layer, '_s029_experts', None)
        if packed is not None:
            groups['grouped_unregistered'] = [getattr(packed, k) for k in ('w13', 'w2', 'gs13', 'gs2')]
        for category, values in groups.items():
            own = categories.setdefault(category, {})
            for value in values:
                if isinstance(value, torch.Tensor) and value.is_cuda and value.numel():
                    storage = value.untyped_storage()
                    key = storage.data_ptr()
                    unique[key] = storage.nbytes()
                    own[key] = storage.nbytes()
    return {'unique_storage_bytes': sum(unique.values()), 'unique_storage_count': len(unique),
            'category_storage_bytes': {k: sum(v.values()) for k, v in categories.items()}}


def child(args):
    import gc
    import torch
    from validate_grouped_loading import (new_layer, fill_checkpoint, CHECKPOINT,
                                         storage_bytes, assert_single_copy)
    from sglang.srt.model_loader.loader import DefaultModelLoader
    from sglang.srt.runtime_context import get_context

    manifest = json.loads(Path('/tmp/okc/manifest.json').read_bytes())
    protocol = manifest['memory_protocol']
    report = {'status': 'RUNNING', 'arm': args.arm, 'seed': args.seed,
              'protocol': protocol, 'measurements': [], 'promotion_eligible': False,
              'fixture_top_k': 2, 'fixture_top_k_affects_weight_shapes': False,
              'torch_version': torch.__version__, 'device': torch.cuda.get_device_name(),
              'allocator_backend': torch.cuda.memory.get_allocator_backend(),
              'allocator_environment': {k: os.environ.get(k) for k in ('PYTORCH_ALLOC_CONF', 'PYTORCH_CUDA_ALLOC_CONF')}}

    def save():
        args.output.write_text(json.dumps(report, indent=2))

    def measure(label, detailed=False):
        torch.cuda.synchronize()
        stats = torch.cuda.memory_stats()
        free, total = torch.cuda.mem_get_info()
        row = {'label': label, 'allocated_bytes': torch.cuda.memory_allocated(),
               'reserved_bytes': torch.cuda.memory_reserved(), 'driver_used_bytes': total - free,
               'inactive_split_bytes': stats.get('inactive_split_bytes.all.current'),
               'active_bytes': stats.get('active_bytes.all.current'),
               'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
               'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
               'allocation_retries': stats.get('num_alloc_retries'), 'ooms': stats.get('num_ooms')}
        if detailed:
            row['segments'] = snapshot_summary(torch.cuda.memory_snapshot())
        report['measurements'].append(row)
        save()
        print(json.dumps(row), flush=True)

    context = get_context().override_server_args()
    context.install()
    try:
        if torch.cuda.get_device_capability() != (9, 0) or 'H200' not in report['device']:
            raise RuntimeError('This diagnostic requires an H200')
        torch.cuda.init()
        gc.collect()
        torch.cuda.empty_cache()
        measure('initial', True)
        layers = []
        for index in range(protocol['layers']):
            layer = new_layer(h=protocol['hidden'], i=protocol['intermediate'], e=protocol['experts'])
            fill_checkpoint(layer, args.seed + index)
            layers.append(layer)
        measure('all_checkpoint_layers', True)
        report['checkpoint_inventory'] = inventory(layers)
        for index, layer in enumerate(layers):
            checkpoint_bytes = storage_bytes([getattr(layer, name) for name in CHECKPOINT])
            DefaultModelLoader.postprocess_weights(layer, torch.device('cuda'))
            if args.arm == 'candidate':
                assert layer._s029_use_grouped and hasattr(layer, '_s029_experts'), 'Grouped path did not execute'
                assert_single_copy(layer, checkpoint_bytes)
            else:
                assert not hasattr(layer, '_s029_experts'), 'Parent unexpectedly used grouped path'
                assert hasattr(layer, 'w13_weight') and hasattr(layer, 'w2_weight'), 'Marlin path did not execute'
            measure('converted_' + str(index + 1), index in (0, 1, 2, 9, 29, 59))
        report['final_inventory'] = inventory(layers)
        measure('all_converted_before_cleanup', True)
        # Match normal final available-memory measurement. Never clean between layers.
        gc.collect()
        torch.cuda.empty_cache()
        measure('all_converted_after_cleanup', True)
        report['status'] = 'PASS'
    except BaseException as exc:
        report.update(status='FAIL', error=type(exc).__name__ + ': ' + str(exc))
        raise
    finally:
        context.restore()
        save()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stock-root', type=Path)
    parser.add_argument('--family', default='loading_memory')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--arm', choices=('parent', 'candidate'))
    args = parser.parse_args()
    if args.arm:
        import torch
        with torch.inference_mode():
            return child(args)
    import importlib.util
    spec = importlib.util.find_spec('sglang')
    root = Path(spec.origin).resolve().parents[2]
    manifest = json.loads(Path('/tmp/okc/manifest.json').read_bytes())
    parent = json.loads(Path('/tmp/okc/parent.manifest.json').read_bytes())
    report = {'status': 'RUNNING', 'family': args.family, 'seed': args.seed, 'arms': {},
              'promotion_eligible': False, 'official_score': None,
              'candidate_patch_sha256': manifest['patch_sha256'],
              'parent_patch_sha256': parent['patch_sha256']}

    def run(arm):
        output = args.output.with_name(args.output.stem + '.' + arm + '.json')
        env = dict(os.environ)
        # A unique cache prefix prevents loading old bytecode after source switches.
        env['PYTHONPYCACHEPREFIX'] = '/tmp/okc/pycache-' + arm + '-' + str(args.seed)
        started = time.monotonic()
        completed = subprocess.run([sys.executable, __file__, '--arm', arm, '--seed', str(args.seed),
                                    '--output', str(output)], env=env, timeout=1100)
        if output.exists():
            report['arms'][arm] = json.loads(output.read_bytes())
            report['arms'][arm]['wall_seconds'] = time.monotonic() - started
        if completed.returncode or report['arms'].get(arm, {}).get('status') != 'PASS':
            raise RuntimeError('Loading child failed: ' + arm)

    try:
        # Reverse pair order in the second process; both arms always start fresh.
        if args.seed % 2 == 0:
            run('candidate')
        with reference_sources(root, args.stock_root, manifest, parent):
            run('parent')
        if args.seed % 2:
            run('candidate')
        if manifest.get('loading_contracts_required'):
            validation = args.output.with_name(args.output.stem + '.loading.json')
            completed = subprocess.run([sys.executable, '/tmp/okc/validate_grouped_loading.py',
                                        '--output', str(validation)], timeout=1800)
            if validation.exists():
                report['loading_validation'] = json.loads(validation.read_bytes())
            if completed.returncode or report.get('loading_validation', {}).get('status') != 'PASS':
                raise RuntimeError('Actual loading/reload/graph contracts failed')
        report['status'] = 'PASS'
    except BaseException as exc:
        report.update(status='FAIL', error=type(exc).__name__ + ': ' + str(exc))
        raise
    finally:
        args.output.write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
