"""Qualify S037 for an L16 CHECK from measured memory and real loader contracts."""
import argparse
import hashlib
import json
from pathlib import Path

from serving.common import ROOT
from serving.build_s037 import NAME, HOOK, BEFORE, AFTER
from serving.build_d037 import NAME as DIAGNOSTIC
from serving.build_d036 import SOURCE, SOURCE_SHA, PARENT, PARENT_SHA
from serving.compose_foundations import load_artifact, read_base_source

PATCH = 'e3c19dcffdee69c332ade96ef520555620f261cb44c7ab3583ee4709a3462860'
IMAGE = 'lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f'
GIB = 2**30
REQUIRED_HARNESS = {'bench_loading_memory.py', 'validate_grouped_loading.py', 'setup_experiment.py'}


def child_identity(session, patch):
    require(session['candidate_patch_sha256'] == patch and session['parent_patch_sha256'] == PARENT_SHA,
            'Child source identity mismatch')
    for name in ('parent', 'candidate'):
        arm = session['arms'][name]
        require(arm['arm'] == name and arm['seed'] == session['seed'], 'Child arm/seed mismatch')
        for key in ('torch_version', 'allocator_backend', 'allocator_environment'):
            require(arm[key] == session['arms']['parent'][key], 'Child environment mismatch: ' + key)


def storage_preserved(old, current):
    expected_bytes = {'parent': 54358272000, 'candidate': 54358302720}
    for arm in ('parent', 'candidate'):
        baseline, repaired = old['arms'][arm], current['arms'][arm]
        for key in ('torch_version', 'allocator_backend', 'allocator_environment'):
            require(baseline[key] == repaired[key], 'Reproduction environment changed: ' + key)
        for data in (baseline, repaired):
            require(data['checkpoint_inventory']['unique_storage_bytes'] == 54358287360
                    and data['checkpoint_inventory']['unique_storage_count'] == 540,
                    'Sixty-layer checkpoint inventory changed')
            require(data['final_inventory']['unique_storage_bytes'] == expected_bytes[arm]
                    and data['final_inventory']['unique_storage_count'] == 540,
                    'Live layer storage missing or aliased')
        require(baseline['final_inventory'] == repaired['final_inventory'], 'Final storage ownership changed')
        require(abs(baseline['measurements'][-1]['allocated_bytes'] - repaired['measurements'][-1]['allocated_bytes']) < 2**20,
                'Live allocator residency changed')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def measurements(session):
    result = {}
    require(session['status'] == 'PASS' and session['family'] == 'loading_memory', 'Session failed')
    for arm in ('parent', 'candidate'):
        data = session['arms'][arm]
        require(data['status'] == 'PASS' and 'H200' in data['device'], 'Arm failed or wrong device')
        require(data['allocator_backend'] == 'native', 'Allocator backend changed')
        require(data['protocol'] == session['arms']['parent']['protocol'], 'Different loading protocols')
        require(data['protocol']['layers'] == 60 and data['protocol']['hidden'] == 4096
                and data['protocol']['intermediate'] == 4096 and data['protocol']['experts'] == 32,
                'Wrong weight geometry')
        require(data['protocol']['all_checkpoint_layers_allocated_before_postprocess'] is True
                and data['protocol']['between_layer_cleanup'] is False, 'Diagnostic schedule changed')
        rows = data['measurements']
        expected = ['initial', 'all_checkpoint_layers'] + ['converted_' + str(i) for i in range(1, 61)]
        expected += ['all_converted_before_cleanup', 'all_converted_after_cleanup']
        require([m['label'] for m in rows] == expected, 'Missing or reordered memory observations')
        for row in rows:
            for key in ('allocated_bytes', 'reserved_bytes', 'driver_used_bytes', 'inactive_split_bytes'):
                require(type(row[key]) is int and row[key] >= 0, 'Invalid memory measurement')
            require(row['ooms'] == 0 and row['allocation_retries'] == 0, 'Memory-pressure fallback obscures cause')
        result[arm] = rows[-1]
    return result


def recovery_gate(baseline, repaired):
    old_excess = baseline['candidate']['reserved_bytes'] - baseline['parent']['reserved_bytes']
    new_excess = repaired['candidate']['reserved_bytes'] - repaired['parent']['reserved_bytes']
    require(old_excess >= 10 * GIB, 'Fragmentation baseline was not reproduced')
    recovery = 1 - max(0, new_excess) / old_excess
    require(recovery >= 0.90, 'Less than90% of reproduced excess recovered')
    require(new_excess <= 0.5 * GIB, 'Clean reservation exceeds matched S018 by more than0.5GiB')
    require(abs(repaired['candidate']['allocated_bytes'] - repaired['parent']['allocated_bytes']) <= 0.5 * GIB,
            'Live weight allocation differs from matched S018')
    return {'baseline_reserved_excess_bytes': old_excess, 'repaired_reserved_excess_bytes': new_excess,
            'recovery_fraction': recovery, 'recovered_reserved_bytes': old_excess - new_excess}


def loading_contracts(data):
    require(data.get('status') == 'PASS' and data.get('full_layer_tested') is True
            and data.get('zero_scales_zero_output') is True, 'Loading validator incomplete')
    require(len(data['loading']) == 2, 'Expected small and full-layer loading validation')
    shapes = {(x['shape']['H'], x['shape']['I'], x['shape']['E']) for x in data['loading']}
    require(shapes == {(256, 128, 3), (4096, 4096, 32)}, 'Wrong loading validator geometry')
    for row in data['loading']:
        h, i, e = (row['shape'][key] for key in ('H', 'I', 'E'))
        checkpoint_bytes = e * 3 * h * i * 9 // 16
        require(row['checkpoint_bytes'] == checkpoint_bytes, 'Checkpoint geometry byte count changed')
        for key in ('reload_same_pointers', 'reload_matches_fresh_pack', 'reload_matches_fresh_output_exact',
                    'changed_weights_change_output', 'eager_matches_replay', 'all_remote_replay_zero'):
            require(row.get(key) is True, 'Loader contract failed: ' + key)
        require(row['ownership'] == {'packed_codes_scale_bytes': checkpoint_bytes, 'retained_checkpoint_bytes': 0,
                                     'global_scale_bytes': e * 8, 'unique_packed_allocations': 4}, 'Packed ownership changed')
        for phase in ('initial_conversion', 'reload_conversion'):
            peak = row[phase]['extra_peak_bytes']
            require(type(peak) is int and 0 <= peak <= 2 * GIB, 'One-layer conversion peak invalid or exceeds bound')
    expected = [({}, True), ({'capability': '(8, 0)'}, False), ({'capability': '(10, 0)'}, False),
                ({'dtype': 'torch.float16'}, False), ({'h': '320'}, False), ({'i': '192'}, False),
                ({'group': '32'}, False), ({'e': '1025'}, False)]
    require([(v.get('arguments'), v.get('grouped')) for v in data['fallbacks']] == expected,
            'Fallback coverage missing')
    require(data['fallbacks'][1].get('original_marlin_loading_and_execution') is True, 'Marlin fallback did not execute')


def review(run_path, baseline_path):
    run_path, baseline_path = Path(run_path).resolve(), Path(baseline_path).resolve()
    run, baseline = read(run_path), read(baseline_path)
    for result, name, patch in ((run, NAME, PATCH), (baseline, DIAGNOSTIC, SOURCE_SHA)):
        require(result['candidate'] == name and result['patch_sha256'] == patch, 'Wrong artifact')
        require(result['status'] == 'PASS' and result['remaining_sandboxes'] == 0, 'Execution or cleanup incomplete')
        require(result['comparison_parent'] == {'candidate': PARENT, 'patch_sha256': PARENT_SHA}, 'Wrong memory comparator')
        require(result['family'] == 'loading_memory' and len(result['sessions']) == 2, 'Wrong process coverage')
        require(all(x['status'] == 'PASS' and x['exit_code'] == 0 for x in result['sessions']), 'Process failed')
    require(run['image'] == baseline['image'] and run['base_commit'] == baseline['base_commit'], 'Environment mismatch')
    for result in (run, baseline):
        require(REQUIRED_HARNESS <= set(result.get('harness_sha256', {})), 'Required harness identities missing')
        require([x['index'] for x in result['sessions']] == [1, 2], 'Duplicated process indices')
    artifact = load_artifact(ROOT / 'candidates' / NAME, read_base_source)
    source = load_artifact(ROOT / 'candidates' / SOURCE, read_base_source)
    require(artifact.manifest['patch_sha256'] == PATCH and source.manifest['patch_sha256'] == SOURCE_SHA,
            'Frozen source changed')
    require(run['image'] == IMAGE and run['base_commit'] == artifact.manifest['base'], 'Wrong pinned environment')
    require(artifact.flags == source.flags, 'Flags changed')
    require(set(artifact.sources) == set(source.sources), 'Source inventory changed')
    for path, text in source.sources.items():
        expected = text.replace(BEFORE, AFTER) if path == HOOK else text
        require(artifact.sources[path] == expected, 'Change outside reviewed initial-pack repair: ' + path)
    require(source.sources[HOOK].count(BEFORE) == 1, 'Initial-pack branch is ambiguous')
    for name, digest in run['harness_sha256'].items():
        if name not in ('run_experiment.py', 'remote_retry.py'):
            require(sha(ROOT / name) == digest, 'Validation harness changed: ' + name)
    results, session_hashes, baseline_hashes = [], {}, {}
    for index in (1, 2):
        name = f'session-{index}.json'
        path, old_path = run_path.with_suffix('') / name, baseline_path.with_suffix('') / name
        session, old = read(path), read(old_path)
        require(session['seed'] == old['seed'] == 1300 + index, 'Fresh-process seed coverage changed')
        require(session['candidate_patch_sha256'] == PATCH and old['candidate_patch_sha256'] == SOURCE_SHA,
                'Session patch identity changed')
        child_identity(session, PATCH)
        child_identity(old, SOURCE_SHA)
        storage_preserved(old, session)
        current, previous = measurements(session), measurements(old)
        require(session['arms']['candidate']['protocol'] == old['arms']['candidate']['protocol'], 'Reproduction schedule changed')
        loading_contracts(session.get('loading_validation', {}))
        results.append({'seed': session['seed'], **recovery_gate(previous, current),
                        'matched_S018': current['parent'], 'S037': current['candidate']})
        session_hashes[name], baseline_hashes[name] = sha(path), sha(old_path)
    return {'decision': 'MEMORY_RECOVERY_QUALIFIES_FOR_L16_CHECK', 'allowed_mode': 'check', 'users': 16,
            'candidate': NAME, 'patch_sha256': PATCH, 'report_path': str(run_path),
            'report_sha256': sha(run_path), 'baseline_path': str(baseline_path), 'baseline_sha256': sha(baseline_path),
            'session_sha256': session_hashes, 'baseline_session_sha256': baseline_hashes,
            'manifest_sha256': sha(ROOT / 'candidates' / NAME / 'manifest.json'),
            'review_implementation_sha256': sha(__file__), 'rows': results,
            'limitations': ['Expert-layer loading only; non-expert model weights and KV service excluded.',
                            'Memory recovery is not a throughput measurement; later-TTFT requires official L16 check.'],
            'score_authorized': False, 'official_score': None, 'leaderboard_delta': 'unmeasured'}


def validate_review_receipt(review_path, run_path, candidate, manifest):
    saved = read(review_path)
    require(candidate == NAME and manifest == read(ROOT / 'candidates' / NAME / 'manifest.json'), 'Wrong preparation artifact')
    fresh = review(run_path, saved['baseline_path'])
    require(saved == fresh, 'Memory review no longer matches current evidence')
    return [{'family': 'loading_memory', 'path': fresh['report_path'], 'report_sha256': fresh['report_sha256'],
             'session_sha256': fresh['session_sha256'], 'decision': fresh['decision'],
             'review_path': str(Path(review_path).resolve()), 'review_sha256': sha(review_path),
             'allowed_mode': 'check', 'users': 16, 'score_authorized': False, 'limitations': fresh['limitations']}]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('report', type=Path)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = review(args.report, args.baseline)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(result['decision'])


if __name__ == '__main__':
    main()
