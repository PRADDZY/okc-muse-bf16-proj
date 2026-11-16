"""Preserve S018 source exactly while registering its separate diagnostic policy."""
import hashlib
import json
from serving.common import ROOT, now, write_json


def main():
    original = ROOT / 'candidates/S018-ep-tile-correction'
    target = ROOT / 'candidates/S026-ep-tiles-diagnostic'
    if target.exists():
        raise RuntimeError('Diagnostic artifact already exists; do not overwrite history')
    source = json.loads((original / 'manifest.json').read_text())
    raw = (original / 'patch.diff').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == source['patch_sha256']
    target.mkdir()
    (target / 'patch.diff').write_bytes(raw)
    (target / 'flags').write_bytes((original / 'flags').read_bytes())
    source.update(name=target.name, family='ep_tiles_diagnostic', created_at=now(),
        source_artifact='S018-ep-tile-correction',
        promotion_status='DIAGNOSTIC_ONLY_PENDING_FULL_MODEL_VALIDATION',
        numerical_policy='exact structural invariants; unchanged precision; quantified roundoff, no bitwise AB veto',
        promotion_eligible=False)
    write_json(target / 'manifest.json', source)
    (target / 'README.md').write_text('''# S026: separate S018 diagnostic

The source and flags are byte-for-byte identical to S018. S018-run1 remains an
exact-gate failure and is not relabeled. New evidence: upstream PR50508 reports
the same formula passing full serving correctness on exact pin297e54fd.

https://github.com/sgl-project/sglang/pull/50508
https://docs.nvidia.com/cuda/floating-point/index.html#core-counts

Before measurement: freeze source/harness hashes and seeds1301/1302. Certify
route coverage independently for every tile; canonical A/A and B/B must be
exact, A/B must be finite. Record A/B ULP/error statistics without stopping on
roundoff. Inspect GEMM1/activation/GEMM2 using diagnostic snapshots excluded
from timing. Selected real-K FP64 dot references retain the processed BF16
operands, accumulator-to-BF16 conversion and BF16 global-scale multiply.
The gamma(K,2^-24) envelope is a diagnostic, not an official correctness gate.

Run all former timing shapes plus64 and heuristic boundaries, with production
alignment during timing. Thirty paired blocks, >=20ms each arm, two fresh
processes, four parent A/A controls. Time complete local MoE and router+MoE.
Every row remains promotion_eligible=false. No score or full-model claim.
Stop for incorrect ownership, nonfinite outputs, within-variant canonical
nondeterminism, invalid timing or resource failure. One diagnosed bug repair
is allowed; no precision/tolerance search. Existing S018 official check is
reconciled separately; no additional official submission is authorized.
''', encoding='utf-8')
    print(source['patch_sha256'])


if __name__ == '__main__':
    main()
