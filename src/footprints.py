"""Analytical 4 KiB page unions for the bytes addressed by each complete physical result."""
import argparse,json
from pathlib import Path
import numpy as np
from bench import ROOT, Layout, fingerprint


def pages(starts,ends):
    mask=ends>starts
    a=np.asarray(starts[mask]//4096,dtype=np.int64)
    b=np.asarray((ends[mask]-1)//4096+1,dtype=np.int64)
    if not len(a): return 0
    order=np.argsort(a,kind='stable')
    a,b=a[order],b[order]
    old=np.maximum.accumulate(b)
    covered=b-np.maximum(a,np.r_[a[0],old[:-1]])
    return int(np.maximum(0,covered).sum())


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    l=Layout(ROOT/'data/layout',2)
    cases=json.loads((ROOT/'evidence/cases.json').read_text())
    out={}
    for case,(depth,seeds) in cases.items():
        n,e,_=l.query('raw',seeds,depth,2_000_000)
        ids=n['id'].to_numpy();src=np.unique(e['src'].to_numpy())
        by={}
        for field,ptr,ix,unit in [('raw_edges',l.ptr,src,4),('packed_edges',l.byteptr,src,1),('urls',l.urlptr,ids,1)]:
            starts=ptr[ix]*unit
            ends=ptr[ix+1]*unit
            if field=='urls': ends=ends-1
            by[field]={'addressed_bytes':int(np.sum(ends-starts,dtype=np.uint64)),'pages_4k':pages(starts,ends)}
        out[case]={'edges':len(e),'nodes':len(n),'node_sha256':fingerprint(n),'edge_sha256':fingerprint(e),'regions':by}
    a.out.write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__': main()
