"""Complete witness-node and relationship tables from a read-only forward crawl layout."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import resource
import time

import numpy as np
import pyarrow as pa

ROOT = Path(__file__).resolve().parents[1]
CLOCK = time.perf_counter
I32MAX = np.iinfo(np.int32).max
EDGE_SCHEMA = pa.schema([("eid",pa.uint64()),("src",pa.int32()),("dst",pa.int32())])
NODE_SCHEMA = pa.schema([("id",pa.int32()),("url",pa.binary())])


def pointer(array):
    return array.ctypes.data


class Layout:
    def __init__(self, folder, threads):
        self.threads = threads
        if not np.little_endian:
            raise ValueError("Expected little-endian host")
        counts = json.loads((folder/"complete").read_text())
        def mapped(name, dtype):
            return np.memmap(folder/name, dtype=dtype, mode="r")
        self.ptr = mapped("edge.u64", "<u8")
        self.byteptr = mapped("byte.u64", "<u8")
        self.raw = mapped("dest.u32", "<u4")
        self.pack = mapped("pack.bin","u1")
        self.urlptr = mapped("url.u64","<u8")
        self.url = mapped("urls.bin","u1")
        if (len(self.ptr)!=counts["nodes"]+1 or len(self.byteptr)!=len(self.ptr)
            or len(self.urlptr)!=len(self.ptr) or len(self.raw)!=counts["arcs"]
            or self.ptr[-1]!=len(self.raw) or self.byteptr[-1]!=len(self.pack)
            or self.urlptr[-1]!=len(self.url)):
            raise ValueError("layout dimensions do not match receipts")
        self.lib=ct.CDLL(str(ROOT/"build/crawl.so"))
        p, i=ct.c_void_p, ct.c_int
        self.lib.gather.argtypes=[i,p,p,p,p,p,i,p,p,i]
        self.lib.gather.restype=None
        self.lib.urls.argtypes=[p,p,p,p,i,p,i]
        self.lib.urls.restype=None
        self.lib.pack_selected.argtypes=[p,p,p,p,i,p,i]
        self.lib.pack_selected.restype=None
        self.gpu=None
        self.window=None
        self.traffic={}

    def upload(self):
        import cupy as cp
        start=CLOCK()
        self.kernel=cp.RawKernel((ROOT/"src/decode.cu").read_text(),"gather")
        self.kernel.compile()
        compiled=CLOCK()
        self.gpu=[]
        free,total=cp.cuda.runtime.memGetInfo()
        required=sum(a.nbytes for a in (self.pack,self.byteptr,self.ptr))
        if required+(128<<20)>free:
            raise MemoryError(f"resident topology needs {required} bytes; free {free}")
        for source in (self.pack,self.byteptr,self.ptr):
            target=cp.empty(source.shape,dtype=source.dtype)
            self.gpu.append(target)
            for off in range(0,source.nbytes,32<<20):
                n=min(source.nbytes-off,32<<20)
                cp.cuda.runtime.memcpy(target.data.ptr+off,source.ctypes.data+off,n,
                                       cp.cuda.runtime.memcpyHostToDevice)
        cp.cuda.runtime.deviceSynchronize()
        free_after,_=cp.cuda.runtime.memGetInfo()
        return {"kernel_init_s":compiled-start,"upload_s":CLOCK()-compiled,
                "resident_bytes":required,"device_total":total,"free_before":free,
                "free_after":free_after,"device_name":cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
                "cupy":cp.__version__}

    def prepare_window(self, budget):
        import cupy as cp
        start=CLOCK()
        self.kernel=cp.RawKernel((ROOT/"src/decode.cu").read_text(),"gather")
        self.kernel.compile()
        self.window=cp.empty(budget, dtype=cp.uint8)
        cp.cuda.runtime.deviceSynchronize()
        return {"arena_bytes":budget,"setup_s":CLOCK()-start}

    def windowed(self, seeds, indptr, out):
        import cupy as cp
        sizes=self.byteptr[seeds+1]-self.byteptr[seeds]
        packed_prefix=np.empty(len(seeds)+1,np.uint64)
        packed_prefix[0]=0
        np.cumsum(sizes,out=packed_prefix[1:])
        # Two offset arrays, dense seed indices, compressed input and decoded output.
        cost=packed_prefix+4*indptr+20*np.arange(len(seeds)+1,dtype=np.uint64)
        start=0
        while start<len(seeds):
            boundary=int(cost[start])+len(self.window)-64
            end=int(np.searchsorted(cost,boundary,side="right"))-1
            if end<=start:
                raise MemoryError("one source exceeds the window arena")
            n=end-start
            bptr=packed_prefix[start:end+1]-packed_prefix[start]
            eptr=indptr[start:end+1]-indptr[start]
            rows=int(eptr[-1])
            if not rows:
                start=end
                continue
            stage=np.empty(int(bptr[-1]),np.uint8)
            self.lib.pack_selected(pointer(self.pack),pointer(self.byteptr),pointer(seeds[start:end]),
                                   pointer(bptr),n,pointer(stage),self.threads)
            cursor=0
            def space(count, dtype):
                nonlocal cursor
                cursor=(cursor+7)&~7
                stop=cursor+count*np.dtype(dtype).itemsize
                if stop>len(self.window):
                    raise AssertionError("window accounting")
                part=self.window[cursor:stop].view(dtype)
                cursor=stop
                return part
            def upload(host):
                part=space(len(host),host.dtype)
                cp.cuda.runtime.memcpy(part.data.ptr,host.ctypes.data,host.nbytes,
                                       cp.cuda.runtime.memcpyHostToDevice)
                self.traffic["h2d_bytes"]+=host.nbytes
                return part
            data,db,de,dr=map(upload,(stage,bptr,eptr,np.arange(n,dtype=np.int32)))
            result=space(rows,np.int32)
            self.kernel(((n+3)//4,), (128,), (data,db,de,dr,de,result,np.int32(n)))
            result.get(out=out[int(indptr[start]):int(indptr[end])],blocking=True)
            self.traffic["d2h_bytes"]+=4*rows
            self.traffic["launches"]+=1
            self.traffic["max_window_used"]=max(cursor,self.traffic["max_window_used"])
            start=end

    def gather(self,method,seeds,indptr,rows):
        out=np.empty(rows,dtype=np.int32)
        if not rows:
            return out
        if method=="window":
            self.windowed(seeds,indptr,out)
        elif method=="gpu":
            import cupy as cp
            block=128
            dseeds,dp=cp.asarray(seeds),cp.asarray(indptr)
            result=cp.empty(rows,dtype=cp.int32)
            self.kernel(((len(seeds)+3)//4,), (block,),
                        (*self.gpu,dseeds,dp,result,np.int32(len(seeds))))
            result.get(out=out,blocking=True)
            self.traffic["launches"]+=1
            self.traffic["h2d_bytes"]+=seeds.nbytes+indptr.nbytes
            self.traffic["d2h_bytes"]+=out.nbytes
        else:
            self.lib.gather(int(method=="packed"),pointer(self.raw),pointer(self.pack),
               pointer(self.ptr),pointer(self.byteptr),pointer(seeds),len(seeds),
               pointer(indptr),pointer(out),self.threads)
        return out

    def node_table(self, ids):
        lens=self.urlptr[ids+1]-self.urlptr[ids]-1
        offsets=np.empty(len(ids)+1,dtype=np.int32)
        offsets[0]=0
        total=int(lens.sum(dtype=np.uint64))
        if total>I32MAX:
            raise OverflowError("URL bytes exceed the Arrow Binary output budget")
        np.cumsum(lens,dtype=np.uint64,out=offsets[1:])
        payload=np.empty(total,np.uint8)
        self.lib.urls(pointer(self.url),pointer(self.urlptr),pointer(ids),pointer(offsets),
                      len(ids),pointer(payload),self.threads)
        binary=pa.Array.from_buffers(pa.binary(),len(ids),[None,pa.py_buffer(offsets),pa.py_buffer(payload)])
        return pa.Table.from_arrays([pa.array(ids),binary],schema=NODE_SCHEMA)

    def query(self, method, seeds, depth, limit):
        t=CLOCK()
        self.traffic={"launches":0,"h2d_bytes":0,"d2h_bytes":0,"max_window_used":0}
        f=np.unique(np.asarray(seeds,dtype=np.int64))
        if len(f) and (f[0]<0 or f[-1]>=len(self.ptr)-1):
            raise ValueError("seed outside crawl")
        f=f.astype(np.int32)
        visited=np.empty(0,np.int32)
        hops=[]
        columns=[]
        total=0
        for level in range(depth):
            ts=CLOCK()
            start=self.ptr[f]
            degrees=self.ptr[f+1]-start
            ptr=np.empty(len(f)+1,np.uint64)
            ptr[0]=0
            np.cumsum(degrees,out=ptr[1:])
            size=int(ptr[-1])
            if total+size>limit:
                raise ValueError("relationship output allowance exceeded")
            expanded=CLOCK()
            dst=self.gather(method,f,ptr,size)
            gathered=CLOCK()
            count=degrees.astype(np.intp)
            src=np.repeat(f,count)
            eid=np.arange(size,dtype=np.uint64)+np.repeat(start-ptr[:-1],count)
            columns.append((eid,src,dst))
            successful=f[degrees!=0]
            known=np.union1d(visited,successful)
            vs=np.unique(dst)
            new=np.setdiff1d(vs,known,assume_unique=True)
            visited=np.union1d(known,vs)
            if len(visited)>limit:
                raise ValueError("node output allowance exceeded")
            hops.append({"frontier":len(f),"edges":size,"degree_s":expanded-ts,
                         "gather_s":gathered-expanded,"host_columns_frontier_s":CLOCK()-gathered})
            total+=size
            f=new
            if not len(f): break
        props=CLOCK()
        nodes=self.node_table(visited)
        urls_done=CLOCK()
        if len(columns)>1:
            eid,src,dst=[np.concatenate(parts) for parts in zip(*columns)]
            order=np.argsort(eid,kind="stable")
            eid,src,dst=eid[order],src[order],dst[order]
        else:
            eid,src,dst=columns[0]
        edges=pa.Table.from_arrays([pa.array(eid),pa.array(src),pa.array(dst)],schema=EDGE_SCHEMA)
        stop=CLOCK()
        return nodes,edges,{"seconds":stop-t,"url_s":urls_done-props,"order_table_s":stop-urls_done,"hops":hops,
                            "output_bytes":nodes.nbytes+edges.nbytes, **self.traffic}


def fingerprint(table):
    digest=hashlib.sha256()
    for col in table.columns:
        arr=col.chunk(0)
        if arr.offset or arr.null_count or col.num_chunks!=1:
            raise ValueError("unexpected output slice, null or chunks")
        for buf in arr.buffers()[1:]:
            if buf is not None:
                digest.update(memoryview(buf))
    return digest.hexdigest()


def snapshot():
    usage=resource.getrusage(resource.RUSAGE_SELF)
    physical=int(next(l.split()[1] for l in Path("/proc/self/io").read_text().splitlines() if l.startswith("read_bytes:")))
    return usage.ru_minflt,usage.ru_majflt,physical,usage.ru_maxrss


def record(file, row):
    file.write(json.dumps(row,separators=(",",":"))+"\n")
    file.flush()
    os.fsync(file.fileno())


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--folder",type=Path,default=ROOT/"data/layout")
    p.add_argument("--cases",type=Path,default=ROOT/"evidence/cases.json")
    p.add_argument("--methods",nargs="+",choices=["raw","packed","gpu","window"],default=["raw","packed"])
    p.add_argument("--window-bytes",type=int,default=1<<20)
    p.add_argument("--threads",type=int,default=len(os.sched_getaffinity(0)))
    p.add_argument("--repeats",type=int,default=7)
    p.add_argument("--limit",type=int,default=2_000_000)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.threads<1 or a.repeats<1 or a.limit<=0: p.error("positive resource settings required")
    with a.out.open("x") as log:
        t=CLOCK()
        layout=Layout(a.folder,a.threads)
        record(log,{"kind":"open","seconds":CLOCK()-t,"python":platform.python_version(),
                   "numpy":np.__version__,"arrow":pa.__version__,"threads":a.threads,
                   "affinity":sorted(os.sched_getaffinity(0)),"host":platform.node()})
        if "gpu" in a.methods:
            record(log,{"kind":"residency",**layout.upload()})
        if "window" in a.methods:
            record(log,{"kind":"window",**layout.prepare_window(a.window_bytes)})
        cases=json.loads(a.cases.read_text())
        reference={}
        for rep in range(a.repeats+1):
            names=list(cases)
            rng=random.Random(8580+rep)
            rng.shuffle(names)
            for name in names:
                depth,seeds=cases[name]
                methods=a.methods.copy()
                rng.shuffle(methods)
                for method in methods:
                    before=snapshot()
                    nodes,edges,times=layout.query(method,seeds,depth,a.limit)
                    after=snapshot()
                    answer={"nodes":len(nodes),"edges":len(edges),"node_sha256":fingerprint(nodes),
                            "edge_sha256":fingerprint(edges)}
                    if answer!=reference.setdefault(name,answer):
                        raise ValueError(f"disagreement for {name} {method}")
                    record(log,{"kind":"query","case":name,"method":method,"rep":rep,
                           "minor_faults":after[0]-before[0],"major_faults":after[1]-before[1],
                           "disk_read_bytes":after[2]-before[2],"process_peak_kib":after[3],**times,**answer})
                    del nodes,edges

if __name__=="__main__":
    main()
