"""Run the same packed SIMD census from explicitly populated private host memory."""
import argparse
import json
import mmap
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from bench import record
from census import cpu_run, memory
from resident_cpu import residency

ROOT = Path(__file__).resolve().parents[1]


def populate(file, dtype):
    size=file.stat().st_size
    pages=mmap.mmap(-1,size,flags=mmap.MAP_PRIVATE|mmap.MAP_ANONYMOUS,prot=mmap.PROT_READ|mmap.PROT_WRITE)
    data=np.frombuffer(pages,dtype=dtype)
    with file.open("rb",buffering=0) as stream:
        view=memoryview(pages)
        pos=0
        while pos<size:
            n=stream.readinto(view[pos:min(pos+(16<<20),size)])
            if not n:raise IOError("early EOF while copying packed topology")
            pos+=n
    return data


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--threads",type=int,required=True)
    a=p.parse_args()
    truth=json.loads((ROOT/"evidence/census-oracle.json").read_text())
    sources=[(ROOT/"data/layout"/n,t) for n,t in (("edge.u64","<u8"),("byte.u64","<u8"),("pack.bin","u1"))]
    required=sum(f.stat().st_size for f,_ in sources)
    avail=1024*int(next(l.split()[1] for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemAvailable:")))
    with a.out.open("x") as log:
        if required+(2<<30)>avail:
            record(log,dict(kind="capacity",required_bytes=required,available_bytes=avail))
            return
        started=perf_counter()
        arrays=[populate(f,t) for f,t in sources]
        record(log,dict(kind="setup",seconds=perf_counter()-started,required_bytes=required,
                        available_bytes=avail,residency=[residency(x) for x in arrays]))
        for threads in (a.threads,1):
            args=SimpleNamespace(build=ROOT/"build",layout="packed",scalar=False,workers=threads)
            fn,meta=cpu_run(args,*arrays)
            for rep in range(3):
                pages=[residency(x) for x in arrays];before=memory();start=perf_counter()
                values,_=fn()
                elapsed=perf_counter()-start;after=memory()
                if values!=[truth["arcs"],truth["sum_dst"],truth["loops"]]:raise ValueError("source oracle mismatch")
                record(log,dict(kind="trial",rep=rep,seconds=elapsed,counts=values,residency=pages,
                        major_faults=after['major_faults']-before['major_faults'],
                        block_inputs=after['block_inputs']-before['block_inputs'],**meta))


if __name__=="__main__":
    main()
