"""Freeze a multilayer loading-memory diagnostic; no submission is produced."""
import hashlib
import json

from serving.common import ROOT, write_json
from serving.build_d036 import SOURCE, SOURCE_SHA, PARENT, PARENT_SHA

NAME = 'D037-s034-loading-memory'


def main():
    source, parent, target = (ROOT / 'candidates' / n for n in (SOURCE, PARENT, NAME))
    if target.exists():
        raise ValueError('Refusing to overwrite a frozen diagnostic')
    original = json.loads((source / 'manifest.json').read_bytes())
    baseline = json.loads((parent / 'manifest.json').read_bytes())
    for directory, manifest, digest in ((source, original, SOURCE_SHA), (parent, baseline, PARENT_SHA)):
        if manifest['patch_sha256'] != digest or hashlib.sha256((directory / 'patch.diff').read_bytes()).hexdigest() != digest:
            raise ValueError('Frozen source identity mismatch')
    if original['base'] != baseline['base']:
        raise ValueError('Different pinned bases')
    manifest = {k: original[k] for k in ('base', 'patch_sha256', 'patch_bytes', 'files', 'flags_sha256')}
    manifest.update(name=NAME, family='loading_memory', status='DIAGNOSTIC_UNTESTED',
        source_artifact={'candidate': SOURCE, 'patch_sha256': SOURCE_SHA},
        comparison_parent={'candidate': PARENT, 'patch_sha256': PARENT_SHA},
        diagnostic_only=True, promotion_eligible=False, official_score=None,
        benchmark_timeout_seconds=2400,
        memory_protocol={'layers': 60, 'hidden': 4096, 'intermediate': 4096, 'experts': 32,
                         'fresh_processes_per_arm': 2, 'initial_cleanup': True,
                         'between_layer_cleanup': False, 'final_cleanup': True,
                         'all_checkpoint_layers_allocated_before_postprocess': True},
        exclusions=['non-expert model weights', 'KV pool', 'graphs', 'full serving score'])
    target.mkdir()
    for name in ('patch.diff', 'flags'):
        (target / name).write_bytes((source / name).read_bytes())
    write_json(target / 'manifest.json', manifest)
    (target / 'README.md').write_text(
        '# D037: loading memory across sixty retained expert layers\n\n'
        'Unchanged S034 versus exact S018, each in a fresh process. Allocate every '
        'checkpoint layer before invoking the real loader postprocess callback. '
        'Do not empty the allocator between layers. Measure allocated, reserved, '
        'inactive split and driver memory before/after final cleanup; inventory '
        'registered tensors and unregistered grouped packed tensors. Synthetic '
        'weights and expert layers only: this is a cause diagnostic, not a score.\n', encoding='utf-8')


if __name__ == '__main__':
    main()
