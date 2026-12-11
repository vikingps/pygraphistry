"""Replay the recorded correctness and timing checks without downloading the graph."""
import json
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import median

from src.check_holdout import check

ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'measurements'
ORACLE = json.loads((ROOT / 'reference/oracle.json').read_text())
COUNTS = json.loads((ROOT / 'reference/census-oracle.json').read_text())


def records(p):
    return [json.loads(line) for line in p.read_text().splitlines()]


def main_calls(folder, gpu):
    common = ['raw', 'packed']
    props = ['raw+plain', 'raw+host', 'packed+host']
    witness = [f'{a}/bitmap/{b}' for a in common for b in ('plain', 'host')]
    specs = [('serial', common, 4), ('witness-serial', witness, 4)]
    if gpu:
        specs.append(('serialprops', props, 4))
        common = common + ['gpu', 'window']
        props = props + ['gpu+host', 'gpu+device', 'raw+device']
        witness = witness + ['gpu/bitmap/host', 'gpu/device/device', 'gpu/device/host', 'raw/bitmap/device']
    n = 0
    for i in range(1, 4):
        specs.extend([(f'q{i}', common, 4), (f'property{i}', props, 4), (f'witness-{i}', witness, 4)])
    for name, methods, passes in specs:
        cases = [c for c in ORACLE if not (name.startswith("witness") and c.endswith("2hop"))]
        expected = set(product(cases, methods, range(passes)))
        for r in records(folder / (name + '.jsonl')):
            if r['kind'] != 'query':
                continue
            key = (r['case'], r['method'], r['rep'])
            valid = isfinite(r['seconds']) and r['seconds'] >= 0
            if not valid or key not in expected or any(r[k] != v for k, v in ORACLE[r['case']].items()):
                raise ValueError((name, key))
            expected.remove(key)
            n += 1
        if expected:
            raise ValueError((name, expected))
    return n


def census():
    totals = [COUNTS['arcs'], COUNTS['sum_dst'], COUNTS['loops']]
    for folder, name, size in [('laptop', 'census', 6), ('t4', 'census', 15), ('t4', 'resident-gpu', 3)]:
        data = records(BASE / folder / (name + '.jsonl'))
        if len({(r['backend'], r['layout'], r['iteration']) for r in data}) != size or len(data) != size:
            raise ValueError((folder, name))
        for r in data:
            if [r['arcs'], r['sum_dst'], r['self_loops']] != totals or not r['passed'] or r['fixture']:
                raise ValueError(r)
    trials = [r for r in records(BASE / 't4/host-anonymous.jsonl') if r['kind'] == 'trial']
    if len(trials) != 6 or any(r['counts'] != totals for r in trials):
        raise ValueError('host census')


def stages():
    for stage in ['seconds', 'degree_s', 'gather_s', 'witness_columns_s', 'url_s']:
        times = []
        for i in range(1, 4):
            rows = records(BASE / 't4' / f'holdout-{i}.jsonl')
            times.append(median(r[stage] * 1000 for r in rows if r.get('case') == 'scatter32768'
                                and r['method'] == 'gpu/device/device/8' and r['rep']))
        print(stage, f'{median(times):.3f} ms')


if __name__ == '__main__':
    total = 0
    for host, n, mode in [('laptop', 14, 'cpu'), ('t4', 8, 't4')]:
        total += main_calls(BASE / host, mode == 't4')
        total += check(BASE / host, n, mode)
    census()
    stages()
    if total != 3284:
        raise ValueError(total)
    print(total, 'complete calls verified, plus 30 census trials')
