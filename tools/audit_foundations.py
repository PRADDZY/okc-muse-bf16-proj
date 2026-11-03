"""Build a historical, explicitly non-predictive 30-shape inventory."""
import ast
import csv
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    source = (ROOT / 'submission.keell0renz_standalone.py').read_text(encoding='utf-8')
    tree = ast.parse(source)
    table = next(ast.literal_eval(node.value) for node in tree.body
                 if isinstance(node, ast.Assign) and any(
                     isinstance(t, ast.Name) and t.id == '_TABLE' for t in node.targets))
    profile = json.loads((ROOT / 'profiles/judge_official_best_1adad13d7d3447a9.json').read_text(encoding='utf-8-sig'))
    totals = {}
    for row in profile['benchmarks']:
        load = row['case']['load']
        totals[load] = totals.get(load, 0) + row['median_ns'] / 1000
    text = (ROOT / 'profiles/daytona_ncu_20261103T125131Z.csv').read_text(encoding='utf-8-sig')
    rows = list(csv.DictReader(io.StringIO(text[text.index('"ID"'):])) )
    units, counters = rows[0], rows[1:]
    metric = 'dram__bytes.sum.per_second'
    assert units[metric] == 'Tbyte/s'
    cases = [('pooler', 128), ('qkv_gate', 128), ('unpooler', 128), ('pooler', 1), ('pooler', 8)]
    ncu = {f'{layer}:{m}': {'kernel': row['Kernel Name'], 'dram_TB_per_s': float(row[metric]),
           'instrumented_us': float(row['gpu__time_duration.sum'])} for (layer, m), row in zip(cases, counters)}
    inventory = []
    for row in profile['benchmarks']:
        case = row['case']; key = f"{case['layer']}:{case['m']}"; total = totals[case['load']]
        inventory.append({'case': key, 'load': case['load'], 'official_effective_us': row['median_ns']/1000,
                          'declared_backend': table[key], 'observed_ncu': ncu.get(key),
                          'score_gain_if_1us_removed_pct': 100*((total/(total-1))**(1/6)-1)})
    output = {'job': profile['job_id'], 'official_score': profile['summary']['speedup'],
              'caveat': 'Historical measurements; declared backend is not runtime attestation. NCU durations are instrumented. Score scenarios are not forecasts.',
              'shapes': inventory}
    path = ROOT / 'research/foundations-inventory-20261103.json'
    path.write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')
    print(f'{len(inventory)} shapes; {len(ncu)} existing profiles; wrote {path}')


if __name__ == '__main__':
    main()
