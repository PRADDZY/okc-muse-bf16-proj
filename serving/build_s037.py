"""S037: prevent measured initial-load allocator splits in grouped packing."""
from functools import lru_cache
import hashlib
import json

from serving import build_candidates as build
from serving.common import ROOT, write_json
from serving.compose_foundations import load_artifact, read_base_source
from serving.build_d037 import NAME as DIAGNOSTIC
from serving.build_d036 import SOURCE, SOURCE_SHA, PARENT, PARENT_SHA

NAME = 'S037-grouped-loading-residency'
HOOK = 'python/sglang/srt/layers/muse_spark/muse_spark_nvfp4_moe.py'
BEFORE = '''        else:
            layer._s029_checkpoint_layout = {
                name: (value.shape, value.dtype) for name, value in zip(names, inputs)
            }
'''
AFTER = '''        else:
            # Previous modules' native weights are now dead. Release their
            # cached segments before smaller packed weights can split them.
            # Reload keeps graph-owned storage and never enters this branch.
            with torch.cuda.device(inputs[0].device):
                torch.cuda.synchronize(inputs[0].device)
                torch.cuda.empty_cache()
            layer._s029_checkpoint_layout = {
                name: (value.shape, value.dtype) for name, value in zip(names, inputs)
            }
'''


def main():
    target = ROOT / 'candidates' / NAME
    if target.exists():
        raise ValueError('Refusing to overwrite a frozen candidate')
    parent = load_artifact(ROOT / 'candidates' / SOURCE, lru_cache(None)(read_base_source))
    if parent.manifest['patch_sha256'] != SOURCE_SHA:
        raise ValueError('Exact S034 required')
    sources = dict(parent.sources)
    sources[HOOK] = build.replace_once(sources[HOOK], BEFORE, AFTER)
    compile(sources[HOOK], HOOK, 'exec')
    build.export(NAME, 'loading_memory', sources)
    manifest = json.loads((target / 'manifest.json').read_bytes())
    diagnostic = json.loads((ROOT / 'candidates' / DIAGNOSTIC / 'manifest.json').read_bytes())
    manifest.update(source_parent={'candidate': SOURCE, 'patch_sha256': SOURCE_SHA},
        comparison_parent={'candidate': PARENT, 'patch_sha256': PARENT_SHA},
        comparison_purpose='Matched S018 memory floor; source change is against S034',
        changed_from_source_parent=[HOOK], memory_protocol=diagnostic['memory_protocol'],
        loading_contracts_required=True, benchmark_timeout_seconds=5400,
        official_score=None, serving_promotion_eligible=False,
        qualification={'minimum_recovery_of_D037_excess': 0.90,
                       'maximum_clean_reserved_over_matched_S018_gib': 0.5,
                       'fresh_processes': 2, 'real_reload_and_graph_contracts': True},
        causal_evidence='results/D037-run1.json',
        unchanged_from_source_parent=[path for path in sources if path != HOOK])
    (target / 'flags').write_bytes(parent.flags)
    manifest['flags_sha256'] = hashlib.sha256(parent.flags).hexdigest()
    write_json(target / 'manifest.json', manifest)
    (target / 'README.md').write_text(
        '# S037: initial grouped-loading residency repair\n\n'
        'Exact S034 plus device-aware synchronization and allocator cleanup at the '
        'start of initial packing only. The prior layer\'s native weight storage is '
        'dead after its loader callback returns. Without cleanup, the next 288MiB '
        'packed allocation splits a cached512MiB native segment, trapping224MiB. '
        'D037 reproduced59 such segments across60 layers. Reload, packed bytes, '
        'numerical kernels, graphs and launch flags are unchanged.\n\n'
        'S018 is the matched memory comparator, not the source parent. Two fresh '
        'processes must recover at least90% of D037 excess, remain within0.5GiB '
        'of S018 clean reserved memory, and pass actual load/reload/graph checks. '
        'No serving gain is claimed until an official check completes.\n', encoding='utf-8')


if __name__ == '__main__':
    main()
