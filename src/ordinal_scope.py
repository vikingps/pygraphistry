"""Measure real returned relationship ordinals directly from the independent source scans."""
import json
from pathlib import Path
from oracle import read_lists,next_frontier
r=Path(__file__).resolve().parents[1]
folder=r/'build/oracle'
table={}
for phase in ('roots','second'):
    wanted=list(map(int,(folder/(phase+'.txt')).read_text().split()))
    grouped,_=read_lists(folder/(phase+'.bin'),wanted,105896555,3738733648,phase=='roots')
    table.update(grouped)
rows={}
truth=json.loads((r/'evidence/oracle.json').read_text())
for name,(depth,seeds) in json.loads((r/'evidence/cases.json').read_text()).items():
    sources=set(seeds)
    if depth==2: sources.update(next_frontier(table,seeds))
    spans=[(a,a+len(b)) for a,b in (table[s] for s in sources) if len(b)]
    size=sum(b-a for a,b in spans)
    if size!=truth[name]['edges']:raise ValueError('source selection differs')
    rows[name]=dict(edges=size,nonempty_sources=len(spans),lowest=min((a for a,b in spans),default=None),
                    highest=max((b-1 for a,b in spans),default=None),
                    edges_over_int32=sum(max(0,b-max(a,1<<31)) for a,b in spans))
(r/'evidence/ordinal-scope.json').write_text(json.dumps(rows,indent=2)+'\n')
