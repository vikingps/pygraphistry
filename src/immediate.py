"""Same frontier repeated consecutively after a separately recorded first exposure."""
import argparse
import json
from pathlib import Path
import random

from bench import ROOT, fingerprint, record, snapshot
from witness import OneHop


def run(layout, cases, oracle, threads, process, target, gpu):
    case = "scatter32768"
    arms = [("raw", "bitmap", "plain", 1), ("raw", "bitmap", "plain", threads),
            ("packed", "bitmap", "plain", threads)]
    if gpu:
        arms.append(("gpu", "device", "device", threads))
    random.Random(70663 + 41 * process).shuffle(arms)
    with target.open("x") as log:
        for top, witness, prop, workers in arms:
            layout.threads = workers
            for rep in range(4):
                before = snapshot()
                nodes, edges, stats = layout.run_one(cases[case][1], top, witness, prop)
                after = snapshot()
                result = {"nodes": len(nodes), "edges": len(edges),
                          "node_sha256": fingerprint(nodes), "edge_sha256": fingerprint(edges)}
                if result != oracle[case]:
                    raise ValueError(f"mismatched consecutive answer in {case}, {top}, {rep}")
                record(log, {"kind": "query", "case": case, "method": f"{top}/{witness}/{prop}/{workers}",
                             "rep": rep, "block_read_bytes": after[2] - before[2],
                             "major_faults": after[1] - before[1], **stats, **result})
                del nodes, edges


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads", type=int, required=True)
    p.add_argument("--process", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", action="store_true")
    a = p.parse_args()
    folder = ROOT / "evidence/holdout"
    layout = OneHop(ROOT / "data/layout", a.threads)
    layout.setup_witness()
    if a.gpu:
        layout.upload()
        layout.upload_urls()
    run(layout, json.loads((folder/"cases.json").read_text()), json.loads((folder/"oracle.json").read_text()),
        a.threads, a.process, a.out, a.gpu)
