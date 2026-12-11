"""Verify early capacity failure and subsequent successful use of the same runtime."""
import argparse, json
from pathlib import Path
import numpy as np
from bench import ROOT, Layout, fingerprint

p=argparse.ArgumentParser()
p.add_argument('--out',type=Path,required=True)
p.add_argument('--gpu',action='store_true')
args=p.parse_args()
cases=json.loads((ROOT/'evidence/cases.json').read_text())
layout=Layout(ROOT/'data/layout',2)
rows=[]
if args.gpu: layout.prepare_window(1<<20)
for name in ('hub','scatter16384'):
    depth, seeds=cases[name]
    f=np.array(seeds,dtype=np.int32)
    count=int(np.sum(layout.ptr[f+1]-layout.ptr[f],dtype=np.uint64))
    for method in (['raw','packed','window'] if args.gpu else ['raw','packed']):
        try:
            layout.query(method,seeds,depth,127)
        except ValueError as e:
            if str(e)!='relationship output allowance exceeded': raise
        else:
            raise AssertionError('oversize query accepted')
        assert layout.traffic['launches']==layout.traffic['d2h_bytes']==layout.traffic['h2d_bytes']==0
        rows.append(dict(case=name,method=method,physical_edges=count,limit=127,error='relationship output allowance exceeded',**layout.traffic))
if args.gpu:
    layout.prepare_window(4096)
    try: layout.query('window',cases['hub'][1],1,2_000_000)
    except MemoryError as e:
        if str(e)!='one source exceeds the window arena': raise
    else: raise AssertionError('one oversized source should fail')
    rows.append(dict(case='hub',method='window',arena=4096,error='one source exceeds the window arena',**layout.traffic))
    layout.prepare_window(1<<20)
    n,e,_=layout.query('window',cases['hub'][1],1,2_000_000)
    rows.append(dict(case='hub',method='window',recovered=True,nodes=len(n),edges=len(e),node_sha256=fingerprint(n),edge_sha256=fingerprint(e)))
args.out.write_text(json.dumps(rows,indent=2)+'\n')
