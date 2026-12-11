"""Freeze new seeds and independently construct their answers from original crawl objects."""
import json
from pathlib import Path
import numpy as np
from oracle import ROOT,NODES,ARCS,topology,finish,verify_source,write_json,digest_file
def main():
    out=ROOT/'evidence/holdout'; work=ROOT/'build/holdout'
    for d in (out,work):d.mkdir(exist_ok=True)
    vec=out/'cases.json';ans=out/'oracle.json'
    if not vec.exists():
        rng=np.random.Generator(np.random.PCG64(0xFDE32026))
        vectors={n:[1,sorted(map(int,rng.choice(NODES,k,replace=False)))] for n,k in
                     [('scatterA8192',8192),('scatterB8192',8192),('scatter32768',32768)]}
        start=int(rng.integers(0,NODES-8192))
        vectors['contiguous8192']=[1,list(range(start,start+8192))]
        write_json(vec,vectors)
    if ans.exists():raise FileExistsError('completed holdout oracle')
    vectors=json.loads(vec.read_text())
    base=ROOT/'data/uk-2007-05'
    verified=verify_source(base,['graph','properties','urls.gz'])
    java=[str(ROOT/'tools/jdk/bin/java'),'-Xmx640m','-cp',
          str(ROOT/'build')+':'+(ROOT/'build/classpath').read_text().strip(),'Oracle']
    topo=topology(java,base,work,vectors,NODES,ARCS)
    answers=finish(topo,base.with_suffix('.urls.gz'),NODES)
    if any(v['edges']>2_000_000 or v['nodes']>2_000_000 for v in answers.values()):
        raise ValueError('holdout exceeded unchanged query limit')
    write_json(ans,answers)
    write_json(out/'provenance.json',{'source_md5':verified,'seed_file_sha256':digest_file(vec),'oracle_sha256':digest_file(ans)})
if __name__=='__main__':main()
