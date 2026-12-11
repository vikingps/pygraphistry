"""Exact one-hop experiment with ordered CPU bitmaps or device discovery of distinct witnesses."""
import argparse, ctypes as ct, json, os, random
from pathlib import Path
import numpy as np
from order import schedule
import pyarrow as pa
from bench import CLOCK, ROOT, EDGE_SCHEMA, NODE_SCHEMA, I32MAX, pointer, fingerprint, snapshot, record
from properties import Properties

class OneHop(Properties):
    def setup_witness(self):
        n=len(self.ptr)-1
        t=CLOCK()
        self.bits=np.zeros((n+63)//64,np.uint64)
        self.summary=np.zeros((len(self.bits)+63)//64,np.uint64)
        self.wlib=ct.CDLL(str(ROOT/'build/witness.so'))
        p,i,z=ct.c_void_p,ct.c_int,ct.c_size_t
        self.wlib.witness.argtypes=[p,z,p,p,i,p,p,z,p];self.wlib.witness.restype=z
        self.wlib.columns.argtypes=[p,i,p,p,p,p];self.wlib.columns.restype=None
        return dict(kind='witness_setup',seconds=CLOCK()-t,witness_bytes=self.bits.nbytes+self.summary.nbytes)

    def run_one(self,seeds,top,wit,prop,limit=2000000):
        t=CLOCK()
        f=np.asarray(seeds,np.int64)
        if len(f) and (f.min()<0 or f.max()>=len(self.ptr)-1):raise ValueError('invalid node ID')
        f=np.unique(f.astype(np.int32));n=len(f)
        starts=self.ptr[f];deg=self.ptr[f+1]-starts
        runs=np.empty(n+1,np.uint64);runs[0]=0;np.cumsum(deg,out=runs[1:])
        m=int(runs[-1])
        if m>limit:raise ValueError('edge limit')
        prepared=CLOCK()
        self.traffic={'h2d_bytes':0,'d2h_bytes':0,'launches':0,'max_window_used':0}
        if top=='gpu' and m:
            import cupy as cp
            ds,dr=cp.asarray(f),cp.asarray(runs)
            dd=cp.empty(m,cp.int32)
            self.kernel(((n+3)//4,),(128,),(*self.gpu,ds,dr,dd,np.int32(n)))
            dst=dd.get();self.traffic.update(launches=1,h2d_bytes=f.nbytes+runs.nbytes,d2h_bytes=dst.nbytes)
        else:
            dst=self.gather(top if top!='gpu' else 'raw',f,runs,m)
        gathered=CLOCK()
        eid=np.empty(m,np.uint64);src=np.empty(m,np.int32)
        self.wlib.columns(pointer(f),n,pointer(starts),pointer(runs),pointer(eid),pointer(src))
        if wit=='device' and m:
            import cupy as cp
            ids_dev=cp.unique(cp.concatenate((ds[dr[1:]!=dr[:-1]],dd)))
            ids=ids_dev.get();self.traffic['d2h_bytes']+=ids.nbytes
        else:
            out=np.empty(min(len(self.ptr)-1,m+n),np.int32)
            size=self.wlib.witness(pointer(dst),m,pointer(f),pointer(runs),n,pointer(self.bits),
                                   pointer(self.summary),len(self.summary),pointer(out))
            ids=out[:size]
        if len(ids)>limit:raise ValueError('node limit')
        retained=CLOCK()
        if prop=='device' and len(ids):
            import cupy as cp
            if wit!='device':
                ids_dev=cp.asarray(ids); self.traffic['h2d_bytes']+=ids.nbytes
            buf,ptr,prefix=self.url_device
            lens=ptr[ids_dev+1]-ptr[ids_dev]+prefix[ids_dev]
            offsets=cp.empty(len(ids)+1,cp.uint64);offsets[0]=0
            cp.cumsum(lens,out=offsets[1:])
            total=int(offsets[-1]);self.traffic['d2h_bytes']+=8
            if total>I32MAX:raise OverflowError('URL bytes exceed Arrow Binary capacity')
            dp=offsets.astype(cp.int32);result=cp.empty(total,cp.uint8)
            self.url_kernel(((len(ids)+3)//4,),(128,),(buf,ptr,prefix,ids_dev,dp,result,np.int32(len(ids))))
            pos=dp.get();values=result.get()
            self.traffic['d2h_bytes']+=pos.nbytes+values.nbytes
            self.traffic['launches']+=1
            arr=pa.Array.from_buffers(pa.binary(),len(ids),[None,pa.py_buffer(pos),pa.py_buffer(values)])
            nodes=pa.Table.from_arrays([pa.array(ids),arr],schema=NODE_SCHEMA)
        else:
            self.placement='host' if prop=='device' else prop
            nodes=self.node_table(ids)
        urls_done=CLOCK()
        edges=pa.Table.from_arrays([pa.array(eid),pa.array(src),pa.array(dst)],schema=EDGE_SCHEMA)
        return nodes,edges,dict(seconds=CLOCK()-t,degree_s=prepared-t,gather_s=gathered-prepared,
                 witness_columns_s=retained-gathered,url_s=urls_done-retained,
                 output_bytes=edges.nbytes+nodes.nbytes,**self.traffic)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,default=ROOT/'data/layout')
    p.add_argument('--cases',type=Path,default=ROOT/'evidence/cases.json')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--gpu',action='store_true');p.add_argument('--threads',type=int,default=len(os.sched_getaffinity(0)))
    p.add_argument('--reps',type=int,default=3)
    p.add_argument("--schedule",choices=["mixed","grouped"],default="grouped")
    a=p.parse_args()
    cases={k:s for k,(h,s) in json.loads(a.cases.read_text()).items() if h==1}
    oracle=json.loads((ROOT/'evidence/oracle.json').read_text())
    methods=[('raw','bitmap','plain'),('packed','bitmap','plain'),('raw','bitmap','host'),('packed','bitmap','host')]
    import re
    suffix=re.search(r'(\d+)$',a.out.stem)
    process=int(suffix[1]) if suffix else 0
    with a.out.open('x') as log:
        l=OneHop(a.folder,a.threads);record(log,l.setup_witness())
        if a.gpu:
            record(log,{'kind':'resident',**l.upload()})
            methods+= [('gpu','bitmap','host'),('gpu','device','host')]
            try: receipt=l.upload_urls()
            except MemoryError as e:record(log,dict(kind='capacity_failure',error=str(e)))
            else:
                record(log,receipt);methods+= [('gpu','device','device'),('raw','bitmap','device')]
        record(log,{'kind':'schedule','style':a.schedule})
        for rep,case,(top,wit,prop) in schedule(cases,methods,a.reps,504330,a.schedule,process):
            before=snapshot();n,e,t=l.run_one(cases[case],top,wit,prop);after=snapshot()
            result=dict(nodes=len(n),edges=len(e),node_sha256=fingerprint(n),edge_sha256=fingerprint(e))
            if result!=oracle[case]:raise ValueError(f'{case} {top}/{wit}/{prop} differs from source')
            record(log,dict(kind='query',case=case,method='/'.join((top,wit,prop)),rep=rep,
                  threads=a.threads,major_faults=after[1]-before[1],disk_read_bytes=after[2]-before[2],
                  peak_rss_kib=after[3],**result,**t))
            del n,e
if __name__=='__main__': main()
