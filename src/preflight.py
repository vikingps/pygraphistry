"""Construct independently enumerated little-endian fixtures and test result semantics."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import numpy as np
from bench import Layout, fingerprint


def lecode(row):
    value=bytearray()
    for tile in range(0,len(row),32):
        items=row[tile:tile+32]
        gaps=[items[0]]+[b-a for a,b in zip(items,items[1:])]
        parts=[g.to_bytes(max(1,(g.bit_length()+7)//8),'little') for g in gaps]
        ctrl=bytearray((len(parts)+3)//4)
        for j,b in enumerate(parts):
            ctrl[j//4] |= (len(b)-1)<<(2*(j%4))
        value.extend(ctrl+b''.join(parts))
    return bytes(value)


def emit(folder, adjacency, urls):
    offsets=[0]; pos=[0]; upos=[0]
    raw=bytearray(); compressed=bytearray(); strings=bytearray()
    for i,row in enumerate(adjacency):
        raw.extend(b''.join(struct.pack('<I',v) for v in row))
        compressed.extend(lecode(row))
        offsets.append(len(raw)//4);pos.append(len(compressed))
        strings.extend(urls[i]+b'\n');upos.append(len(strings))
    for name,obj in [('dest.u32',raw),('pack.bin',compressed),('urls.bin',strings)]:
        (folder/name).write_bytes(obj)
    for name,arr in [('edge.u64',offsets),('byte.u64',pos),('url.u64',upos)]:
        (folder/name).write_bytes(np.asarray(arr,dtype='<u8').tobytes())
    (folder/'complete').write_text(json.dumps({'arcs':offsets[-1],'nodes':len(urls)}))


def run(methods):
    n=360
    adjacency=[[] for _ in range(n)]
    adjacency[0]=[0,1,2,3,255,256,359]
    for i in [1,2,3,31,32,33,63,64,65]:
        adjacency[i]=list(range(i))
    adjacency[359]=[0,1,359]
    urls=[f'http://example/{i}'.encode() for i in range(n)]
    urls[1]=b'';urls[255]=bytes([128,0,32])
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp); emit(folder,adjacency,urls); layout=Layout(folder,2)
        if 'gpu' in methods: layout.upload()
        if 'window' in methods: layout.prepare_window(720)
        for method in methods:
            for seeds in [[],[100],[359],[2,2,1,0],[31,32,33,63,64,65]]:
                for depth in (1,2):
                    edges=[]; visited=set(); frontier=set(seeds); off=0
                    base=np.cumsum([0]+list(map(len,adjacency)))[:-1]
                    for _ in range(depth):
                        step=[(int(base[s])+j,s,d) for s in frontier for j,d in enumerate(adjacency[s])]
                        edges.extend(step)
                        visited.update(s for _,s,d in step)
                        dest={d for _,s,d in step}
                        frontier=dest-visited;visited.update(dest)
                    edges.sort()
                    node,edge,timing=layout.query(method,seeds,depth,20000)
                    assert edge.to_pylist()==[{'eid':e,'src':s,'dst':d} for e,s,d in edges]
                    assert node.to_pylist()==[{'id':v,'url':urls[v]} for v in sorted(visited)]
                    assert len(fingerprint(node))==len(fingerprint(edge))==64
            for seeds,limit in [([-1],10),([n],10),([0],1)]:
                try: layout.query(method,seeds,1,limit)
                except ValueError: pass
                else: raise AssertionError('expected rejection')
    print(json.dumps({'methods':methods,'complete_answers_per_method':10,'expected_rejections_per_method':3}))

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--methods',nargs='+',default=['raw','packed'])
    run(a.parse_args().methods)
