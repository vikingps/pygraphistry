"""Reject incomplete process matrices and any result that differs from the independent crawl oracle."""
import argparse,json
from itertools import product
from pathlib import Path
from statistics import median

KEYS=('nodes','edges','node_sha256','edge_sha256')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('files',type=Path,nargs='+')
    p.add_argument('--oracle',type=Path,required=True)
    p.add_argument('--methods',nargs='+',required=True)
    p.add_argument('--repeats',type=int,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    oracle=json.loads(a.oracle.read_text()); groups={}; verified=0; by_process={}
    for f in a.files:
        rows=[json.loads(l) for l in f.read_text().splitlines()]
        seen=set()
        for row in rows:
            if row['kind']!='query':continue
            c,m,rep=row['case'],row['method'],row['rep']
            key=c,m,rep
            if key in seen or any(row[k]!=oracle[c][k] for k in KEYS):
                raise ValueError(f'{f.name} failed {key}')
            seen.add(key);verified+=1
            if rep:
                groups.setdefault((c,m),{}).setdefault(f.name,[]).append(row)
        if seen!=set(product(oracle,a.methods,range(a.repeats+1))):
            raise ValueError(f'{f.name}: unexpected or incomplete matrix of {len(seen)} rows')
        by_process[f.name]=len(seen)
    summary={}
    for (c,m),procs in groups.items():
        stats={}
        for stat in ['seconds','url_s','order_table_s','disk_read_bytes','output_bytes','h2d_bytes','d2h_bytes','process_peak_kib']:
            medians=[median(r[stat] for r in rs) for rs in procs.values()]
            stats[stat]=dict(median_of_process_medians=median(medians),process_medians=medians,
                       minimum=min(r[stat] for rs in procs.values() for r in rs),
                       maximum=max(r[stat] for rs in procs.values() for r in rs))
        ms=[median(sum(h['gather_s'] for h in row['hops']) for row in batch) for batch in procs.values()]
        stats['gather_s']={'median_of_process_medians':median(ms),'process_medians':ms}
        summary.setdefault(c,{})[m]=stats
    a.out.write_text(json.dumps({'verified_queries':verified,'by_process':by_process,'repeats':a.repeats,
                                 'oracle':a.oracle.name,'summary':summary},indent=2)+'\n')
    print(f'{verified} query states matched all independent ordered values')
if __name__=='__main__': main()
