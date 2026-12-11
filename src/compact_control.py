"""Compare host retrieval from the same compact URL data used on the accelerator."""
import argparse
import json
from pathlib import Path

from bench import ROOT, fingerprint, record, snapshot
from order import schedule
from witness import OneHop


def run(layout, cases, oracle, threads, process, target):
    arms = ["raw", "packed"]
    layout.threads = threads
    def measure(file, kind, case, topology, rep):
        before = snapshot()
        nodes, edges, metrics = layout.run_one(cases[case][1], topology, "bitmap", "host")
        after = snapshot()
        answer = dict(nodes=len(nodes), edges=len(edges),
                      node_sha256=fingerprint(nodes), edge_sha256=fingerprint(edges))
        if answer != oracle[case]:
            raise ValueError(f"compact CPU output differs for {case}")
        record(file, dict(kind=kind, case=case, method=f"{topology}/bitmap/host/{threads}",
                          rep=rep, **metrics, **answer, block_read_bytes=after[2]-before[2],
                          major_faults=after[1]-before[1]))
    with target.open("x") as log:
        for rep, case, top in schedule(cases,arms,2,99402,"grouped",process):
            measure(log,"query",case,top,rep)
        order = arms if process%2 else list(reversed(arms))
        for top in order:
            for rep in range(4):
                measure(log,"consecutive","scatter32768",top,rep)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads",type=int,required=True)
    p.add_argument("--process",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    base=ROOT/"evidence/holdout"
    graph=OneHop(ROOT/"data/layout",args.threads);graph.setup_witness()
    run(graph,json.loads((base/"cases.json").read_text()),json.loads((base/"oracle.json").read_text()),
        args.threads,args.process,args.out)
