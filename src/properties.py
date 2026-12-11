"""A matched placement experiment for URL retrieval on a frozen prepared crawl."""
from pathlib import Path
import argparse, ctypes as ct, json, os, random
import numpy as np
from order import schedule
import pyarrow as pa
from bench import CLOCK, I32MAX, NODE_SCHEMA, ROOT, Layout, fingerprint, pointer, record, snapshot


class Properties(Layout):
    def __init__(self,folder,threads):
        super().__init__(folder,threads)
        if not (folder/'urlpack.complete').is_file():
            raise ValueError("URL build receipt missing")
        self.suffix=np.memmap(folder/'suffix.bin',dtype='u1',mode='r')
        self.sptr=np.memmap(folder/'suffix.u64',dtype='<u8',mode='r')
        self.lcp=np.memmap(folder/'prefix.u16',dtype='<u2',mode='r')
        if len(self.sptr)!=len(self.ptr) or self.sptr[-1]!=len(self.suffix) or len(self.lcp)+1!=len(self.ptr):
            raise ValueError("invalid dimensions for compact properties")
        p,i=ct.c_void_p,ct.c_int
        self.lib.packed_urls.argtypes=[p,p,p,p,p,i,p,i]
        self.lib.packed_urls.restype=None

    def upload_urls(self):
        import cupy as cp
        start=CLOCK()
        self.url_kernel=cp.RawKernel((ROOT/'src/urls.cu').read_text(),'urls')
        self.url_kernel.compile()
        compiled=CLOCK()
        free,total=cp.cuda.runtime.memGetInfo()
        required=sum(a.nbytes for a in (self.suffix,self.sptr,self.lcp))
        if required+(128<<20)>free:
            raise MemoryError(f"URL index needs {required} bytes, free {free}")
        self.url_device=[]
        for source in (self.suffix,self.sptr,self.lcp):
            target=cp.empty(source.shape,dtype=source.dtype)
            self.url_device.append(target)
            for k in range(0,source.nbytes,32<<20):
                cp.cuda.runtime.memcpy(target.data.ptr+k,source.ctypes.data+k,min(32<<20,source.nbytes-k),
                                       cp.cuda.runtime.memcpyHostToDevice)
        cp.cuda.runtime.deviceSynchronize()
        return dict(kind='url_residency',required=required,free_before=free,free_after=cp.cuda.runtime.memGetInfo()[0],
                    kernel_init_s=compiled-start,upload_s=CLOCK()-compiled)

    def node_table(self,ids):
        if self.placement=='plain': return super().node_table(ids)
        sizes=self.sptr[ids+1]-self.sptr[ids]+self.lcp[ids]
        total=int(sizes.sum(dtype=np.uint64))
        if total>I32MAX: raise OverflowError("URL bytes exceed Arrow Binary capacity")
        offsets=np.empty(len(ids)+1,np.int32); offsets[0]=0
        np.cumsum(sizes,dtype=np.uint64,out=offsets[1:])
        payload=np.empty(total,np.uint8)
        if self.placement=='device' and total:
            import cupy as cp
            di,dp=cp.asarray(ids),cp.asarray(offsets)
            result=cp.empty(total,np.uint8)
            self.url_kernel(((len(ids)+3)//4,),(128,),(*self.url_device,di,dp,result,np.int32(len(ids))))
            result.get(out=payload,blocking=True)
            self.traffic['launches']+=1
            self.traffic['h2d_bytes']+=ids.nbytes+offsets.nbytes
            self.traffic['d2h_bytes']+=payload.nbytes
        elif total:
            self.lib.packed_urls(pointer(self.suffix),pointer(self.sptr),pointer(self.lcp),pointer(ids),
                                 pointer(offsets),len(ids),pointer(payload),self.threads)
        arr=pa.Array.from_buffers(pa.binary(),len(ids),[None,pa.py_buffer(offsets),pa.py_buffer(payload)])
        return pa.Table.from_arrays([pa.array(ids),arr],schema=NODE_SCHEMA)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,default=ROOT/'data/layout')
    p.add_argument('--cases',type=Path,default=ROOT/'evidence/cases.json')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--reps',type=int,default=4)
    p.add_argument('--threads',type=int,default=len(os.sched_getaffinity(0)))
    p.add_argument('--gpu',action='store_true')
    p.add_argument("--schedule",choices=["mixed","grouped"],default="grouped")
    a=p.parse_args()
    cases=json.loads(a.cases.read_text())
    spec=[('raw','plain'),('raw','host'),('packed','host')]
    import re
    suffix=re.search(r'(\d+)$',a.out.stem)
    process=int(suffix[1]) if suffix else 0
    with a.out.open('x') as log:
        l=Properties(a.folder,a.threads)
        if a.gpu:
            record(log,{'kind':'topology_residency',**l.upload()})
            spec.append(('gpu','host'))
            try: rec=l.upload_urls()
            except MemoryError as e:
                record(log,{'kind':'capacity_failure','error':str(e)})
                import cupy as cp
                l.gpu=None
                cp.get_default_memory_pool().free_all_blocks()
                spec.remove(('gpu','host'))
                try: standalone=l.upload_urls()
                except MemoryError as isolated:
                    record(log,{'kind':'property_capacity_failure','error':str(isolated)})
                else:
                    record(log,standalone)
                    spec.extend([('raw','device'),('packed','device')])
            else: record(log,rec);spec.extend([('gpu','device'),('raw','device')])
        ref={}
        record(log,{'kind':'schedule','style':a.schedule})
        for rep,case,(topology,l.placement) in schedule(cases,spec,a.reps,38247,a.schedule,process):
            h,seeds=cases[case]
            before=snapshot();n,e,t=l.query(topology,seeds,h,2_000_000);after=snapshot()
            result={'nodes':len(n),'edges':len(e),'node_sha256':fingerprint(n),'edge_sha256':fingerprint(e)}
            if result!=ref.setdefault(case,result): raise ValueError('result mismatch')
            record(log,{'kind':'query','case':case,'method':topology+'+'+l.placement,'rep':rep,
                   'major_faults':after[1]-before[1],'disk_read_bytes':after[2]-before[2],
                   'process_peak_kib':after[3],**result,**t})
            del n,e

if __name__=='__main__': main()
