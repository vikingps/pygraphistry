"""Warm SIMD control with the complete identical compressed topology prefetched on the host."""
import argparse,ctypes as ct,json,mmap,os,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from census import inputs,cpu_run,memory

ROOT=Path(__file__).resolve().parents[1]
def residency(arr):
    page=os.sysconf('SC_PAGE_SIZE')
    count=(arr.nbytes+page-1)//page
    flags=np.empty(count,np.uint8)
    f=ct.CDLL(None,use_errno=True).mincore
    f.argtypes=[ct.c_void_p,ct.c_size_t,ct.c_void_p]
    if f(arr.ctypes.data,arr.nbytes,flags.ctypes.data):raise OSError(ct.get_errno(),'mincore')
    return int(np.count_nonzero(flags&1)),count

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path)
    p.add_argument('--threads',type=int,default=len(os.sched_getaffinity(0)))
    a=p.parse_args()
    oracle=json.loads((ROOT/'evidence/census-oracle.json').read_text())
    with a.out.open('x') as log:
        def save(row):log.write(json.dumps(row)+'\n');log.flush();os.fsync(log.fileno())
        start=time.perf_counter()
        _,edge,bptr,data=inputs(ROOT/'data/layout',True)
        arrays=(edge,bptr,data)
        required=sum(x.nbytes for x in arrays)
        # Page-aligned, exact original mappings. No system cache drop or artificial memory cap.
        before=[residency(x) for x in arrays]
        touch=0
        for arr in arrays:
            vals=arr.view('u1')
            touch+=int(vals[::os.sysconf('SC_PAGE_SIZE')].sum(dtype=np.uint64))
        now=[residency(x) for x in arrays]
        save(dict(kind='prefetch',seconds=time.perf_counter()-start,bytes=required,before=before,after=now,read_checksum=touch))
        for threads in sorted(set([1,a.threads]),reverse=True):
            args=SimpleNamespace(build=ROOT/'build',layout='packed',scalar=False,workers=threads)
            fn,meta=cpu_run(args,edge,bptr,data)
            for rep in range(3):
                resident_before=[residency(x) for x in arrays]
                m=memory();start=time.perf_counter();v,_=fn();secs=time.perf_counter()-start
                post=memory()
                if v!=[oracle['arcs'],oracle['sum_dst'],oracle['loops']]:raise ValueError('census differs')
                save(dict(kind='trial',rep=rep,seconds=secs,counts=v,residency=resident_before,
                     major_faults=post['major_faults']-m['major_faults'],block_inputs=post['block_inputs']-m['block_inputs'],**meta))
if __name__=='__main__':main()
