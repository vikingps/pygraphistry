"""Run the same full-topology census on one host, retaining each completed trial."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("data/layout"))
    parser.add_argument("--publisher", type=Path, default=Path("data/uk-2007-05.stats"))
    parser.add_argument("--oracle", type=Path, default=Path("evidence/census-oracle.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1 or args.workers < 1:
        parser.error("counts must be positive")
    args.output.mkdir(exist_ok=True, parents=True)
    order = [("cpu", "raw"), ("cpu", "packed")] if args.cpu_only else [
        ("cpu", "raw"), ("resident", "packed"), ("cpu", "packed"), ("stream", "raw"), ("stream", "packed")]
    hashes = {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in ("census.cpp", "census.cu", "census.py")}
    meta = json.loads((args.directory / "complete").read_text())
    oracle = json.loads(args.oracle.read_text())
    if oracle["arcs"] != meta["arcs"] or oracle["loops"] != meta["loops"]:
        raise ValueError("independent BVGraph census disagrees with prepared layout receipt")
    expected = oracle["sum_dst"]
    for backend, layout in order:
        prefix = f"{backend}-{layout}"
        old = []
        for p in sorted(args.output.glob(prefix + "-*.json")):
            record = json.loads(p.read_text())
            if not (record["passed"] and record["backend"] == backend and record["layout"] == layout
                    and record["source_sha256"] == hashes and record["arcs"] == meta["arcs"]
                    and record["nodes"] == meta["nodes"] and record["self_loops"] == meta["loops"]
                    and record["publisher"] and (backend != "cpu" or record["workers"] == args.workers)):
                raise ValueError(f"existing receipt differs from requested campaign: {p}")
            old.append(record)
            if expected is not None and record["sum_dst"] != expected:
                raise ValueError(f"saved destination sum mismatch: {p}")
            expected = record["sum_dst"]
        todo = args.repeats - len(old)
        if todo <= 0:
            continue
        command = [sys.executable, str(HERE / "census.py"), "--directory", str(args.directory),
                   "--backend", backend, "--layout", layout, "--publisher-stats", str(args.publisher),
                   "--workers", str(args.workers), "--repeats", str(todo)]
        if expected is not None:
            command.extend(["--expected-sum", str(expected)])
        begin = time.time_ns()
        with subprocess.Popen(command, text=True, stdout=subprocess.PIPE) as proc:
            for index, line in enumerate(proc.stdout, start=len(old)):
                record = json.loads(line)
                if not record["passed"] or expected is not None and record["sum_dst"] != expected:
                    raise ValueError(f"failed census: {record}")
                expected = record["sum_dst"]
                record["attempt_ns"] = begin
                receipt = args.output / f"{prefix}-{index:02d}.json"
                tmp = receipt.with_suffix(".partial")
                tmp.write_text(json.dumps(record, indent=2) + "\n")
                os.replace(tmp, receipt)
                print(prefix, index, record["elapsed_s"], "seconds", "sum", expected, flush=True)
            code = proc.wait()
            if code:
                raise subprocess.CalledProcessError(code, command)
        if len(list(args.output.glob(prefix + "-*.json"))) < args.repeats:
            raise ValueError("process exited before receipts completed")


if __name__ == "__main__":
    main()
