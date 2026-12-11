"""Collect separate synchronized CUDA event diagnostics for existing query kernels."""
import argparse,json,shutil,subprocess
from pathlib import Path
import numpy as np
import cupy as cp
from bench import Layout, ROOT, fingerprint, record

class Traced(Layout):
    def gather(self,method,seeds,indptr,rows):
        if not rows: return np.empty(0,np.int32)
        out=np.empty(rows,np.int32)
        events=[cp.cuda.Event() for _ in range(4)]
        events[0].record()
        ds,dp=cp.asarray(seeds),cp.asarray(indptr)
        result=cp.empty(rows,cp.int32)
        events[1].record()
        self.kernel(((len(seeds)+3)//4,), (128,),(*self.gpu,ds,dp,result,np.int32(len(seeds))))
        events[2].record()
        result.get(out=out,blocking=True)
        events[3].record(); events[3].synchronize()
        admitted_bytes=int((self.byteptr[seeds+1]-self.byteptr[seeds]).sum(dtype=np.uint64))
        spans=[float(cp.cuda.get_elapsed_time(a,b)) for a,b in zip(events,events[1:])]
        self.probes.append(dict(upload_and_allocation_ms=spans[0],kernel_ms=spans[1],
                                return_interval_ms=spans[2],admitted_payload_bytes=admitted_bytes,
                                decoded_bytes=out.nbytes))
        self.traffic['launches']+=1;self.traffic['h2d_bytes']+=seeds.nbytes+indptr.nbytes
        self.traffic['d2h_bytes']+=out.nbytes
        return out

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    cases=json.loads((ROOT/'evidence/cases.json').read_text())
    oracle=json.loads((ROOT/'evidence/oracle.json').read_text())
    inventory={}
    for tool in ['nsys','ncu']:
        executable=shutil.which(tool)
        inventory[tool]=subprocess.run([executable,'--version'],capture_output=True,text=True).stdout.strip() if executable else None
    with args.out.open('x') as log:
        layout=Traced(ROOT/'data/layout',2)
        record(log,{'kind':'setup','inventory':inventory,**layout.upload()})
        for rep in range(3):
            for name in ('hub','scatter2hop','scatter16384','local2048'):
                d,seeds=cases[name];layout.probes=[]
                n,e,t=layout.query('gpu',seeds,d,2_000_000)
                result={'nodes':len(n),'edges':len(e),'edge_sha256':fingerprint(e),'node_sha256':fingerprint(n)}
                if result!=oracle[name]:raise ValueError(name)
                record(log,{'kind':'diagnostic','case':name,'rep':rep,'events':layout.probes,**t,**result})
if __name__=='__main__':main()
