"""Verify every ordered field digest and produce nested process medians for the bitmap study."""
from collections import defaultdict
import argparse,json
from itertools import product
from pathlib import Path
from statistics import median
ROOT=Path(__file__).resolve().parents[1]
E=ROOT/'evidence'
def main():
    p=argparse.ArgumentParser();p.add_argument('files',nargs='+',type=Path)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--gpu',action='store_true')
    a=p.parse_args()
    oracle=json.loads((E/'oracle.json').read_text())
    cases={k for k,(h,s) in json.loads((E/'cases.json').read_text()).items() if h==1}
    groups=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    verified=0
    for f in a.files:
        seen=set(); rows=[json.loads(l) for l in f.read_text().splitlines()]
        methods={'raw/bitmap/plain','raw/bitmap/host','packed/bitmap/host','packed/bitmap/plain'}
        if a.gpu:
            methods.update({'gpu/bitmap/host','gpu/device/host'})
            if not any(row['kind']=='capacity_failure' for row in rows):methods.update({'gpu/device/device','raw/bitmap/device'})
        for x in rows:
            if x['kind']!='query':continue
            c,m,rep=x['case'],x['method'],x['rep']
            if any(x[k]!=v for k,v in oracle[c].items()) or (c,m,rep) in seen:raise ValueError(f'{f} {c}')
            seen.add((c,m,rep));verified+=1
            if rep:groups[c][m][f.name].append(x)
        if seen!=set(product(cases,methods,range(4))):raise ValueError(f'{f} incomplete matrix')
    output={'verified_queries':verified,'summary':{}}
    for c,arms in groups.items():
        output['summary'][c]={}
        for m,procs in arms.items():
            stats={}
            for k in ('seconds','gather_s','witness_columns_s','url_s','h2d_bytes','d2h_bytes','output_bytes','disk_read_bytes'):
                samples=[median(row[k] for row in rs) for rs in procs.values()]
                stats[k]={'process_medians':samples,'median':median(samples),
                    'min':min(row[k] for rs in procs.values() for row in rs),
                    'max':max(row[k] for rs in procs.values() for row in rs)}
            output['summary'][c][m]=stats
    a.out.write_text(json.dumps(output,indent=2)+'\n')
    print(verified,'independent one-hop answers matched')
if __name__=='__main__':main()
