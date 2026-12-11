"""Predefined query vectors independent of measured results."""
import json
from pathlib import Path
import numpy as np

N=105896555

def definitions():
    rng=np.random.Generator(np.random.PCG64(221203))
    def scatter(n):
        return sorted(map(int,rng.choice(N,n,replace=False)))
    return {
        'dangling': (1,[7]),
        'hub': (1,[73718118]),
        'tail64': (1,list(range(N-64,N))),
        'local2048': (1,list(range(34900000,34902048))),
        'scatter2048': (1,scatter(2048)),
        'scatter16384': (1,scatter(16384)),
        'local2hop': (2,list(range(34900000,34900016))),
        'scatter2hop': (2,scatter(32)),
    }

if __name__=='__main__':
    r=Path(__file__).resolve().parents[1]
    cases=definitions()
    (r/'evidence/cases.json').write_text(json.dumps(cases, separators=(',',':'))+'\n')
    second=set(s for depth,seeds in cases.values() if depth==2 for s in seeds)
    seeds=set(s for _,seeds in cases.values() for s in seeds)
    (r/'build/oracle-seeds.tsv').write_text(''.join(f'{s} {int(s in second)}\n' for s in sorted(seeds)))
