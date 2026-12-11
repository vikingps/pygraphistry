"""Fixed physical arms on four new seed vectors, checked against source-only answers."""
import argparse,json,os,random
from pathlib import Path
from bench import ROOT,record,fingerprint,snapshot
from order import schedule
from witness import OneHop

def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu',action='store_true')
    p.add_argument('--threads',type=int,default=len(os.sched_getaffinity(0)));p.add_argument('--out',required=True,type=Path)
    p.add_argument('--process',required=True,type=int)
    p.add_argument("--schedule",choices=["mixed","grouped"],default="grouped")
    p.add_argument('--immediate',action='store_true',help='append consecutive repeats to a separate receipt')
    p.add_argument('--compact-controls',action='store_true',default=False)
    a=p.parse_args();folder=ROOT/'evidence/holdout'
    cases=json.loads((folder/'cases.json').read_text());truth=json.loads((folder/'oracle.json').read_text())
    arms=[('raw','bitmap','plain',1),('packed','bitmap','plain',a.threads),('raw','bitmap','plain',a.threads)]
    with a.out.open('x') as log:
        l=OneHop(ROOT/'data/layout',a.threads);record(log,l.setup_witness())
        if a.gpu:
            record(log,{'kind':'resident',**l.upload()});record(log,l.upload_urls())
            arms.extend([('gpu','device','device',a.threads),('gpu','bitmap','plain',a.threads)])
        record(log,{'kind':'schedule','style':a.schedule})
        for rep,c,(top,wit,prop,threads) in schedule(cases,arms,2,99402,a.schedule,a.process):
            l.threads=threads;before=snapshot();n,e,t=l.run_one(cases[c][1],top,wit,prop);after=snapshot()
            ans=dict(nodes=len(n),edges=len(e),node_sha256=fingerprint(n),edge_sha256=fingerprint(e))
            if ans!=truth[c]:raise ValueError(c)
            record(log,dict(kind='query',case=c,method='/'.join((top,wit,prop,str(threads))),rep=rep,
                        **t,**ans,block_read_bytes=after[2]-before[2]))
            del n,e
    if a.immediate:
        from immediate import run
        run(l,cases,truth,a.threads,a.process,a.out.with_suffix('.immediate.jsonl'),a.gpu)
    if a.compact_controls:
        from compact_control import run
        run(l,cases,truth,a.threads,a.process,a.out.with_suffix('.compact.jsonl'))
if __name__=='__main__':main()
