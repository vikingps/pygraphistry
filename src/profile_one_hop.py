"""Return and independently verify the largest held-out answer during the counter probe."""
import json
from pathlib import Path
from bench import ROOT, fingerprint
from witness import OneHop

def main():
    base = ROOT/"evidence/holdout"
    case = "scatter32768"
    seeds = json.loads((base/"cases.json").read_text())[case][1]
    oracle = json.loads((base/"oracle.json").read_text())[case]
    graph = OneHop(ROOT/"data/layout", 2)
    graph.setup_witness()
    graph.upload()
    graph.upload_urls()
    nodes, edges, _ = graph.run_one(seeds, "gpu", "device", "device")
    answer = dict(nodes=len(nodes), edges=len(edges), node_sha256=fingerprint(nodes),
                  edge_sha256=fingerprint(edges))
    if answer != oracle:
        raise ValueError("instrumented query differs from source oracle")
    print(json.dumps(answer))


if __name__ == "__main__":
    main()
