"""Verify every timed row and report within-process and between-process medians."""
import argparse
import json
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import median


def check(folder, count, mode):
    oracle = json.loads((Path(__file__).resolve().parents[1]/"reference/holdout-oracle.json").read_text())
    cpu = {"raw/bitmap/plain/1", f"raw/bitmap/plain/{count}", f"packed/bitmap/plain/{count}",
           f"raw/bitmap/host/{count}", f"packed/bitmap/host/{count}"}
    results = defaultdict(list)
    verified = 0
    for i in range(1, 4):
        files = [folder/f"holdout-{i}{suffix}.jsonl" for suffix in ("", ".immediate", ".compact")]
        expected = set()
        for phase, cases, passes in [("rotating", oracle, 3), ("consecutive", ["scatter32768"], 4)]:
            arms = set(cpu)
            if mode == "t4":
                arms.add(f"gpu/device/device/{count}")
                if phase == "rotating":
                    arms.add(f"gpu/bitmap/plain/{count}")
            expected.update(product([phase], cases, arms, range(passes)))
        within = defaultdict(list)
        for path in files:
            for line in path.read_text().splitlines():
                row = json.loads(line)
                if row["kind"] not in {"query", "consecutive"}:
                    continue
                burst = ".immediate." in path.name or row["kind"] == "consecutive"
                key = ("consecutive" if burst else "rotating", row["case"], row["method"], row["rep"])
                if key not in expected or any(row[k] != v for k,v in oracle[row["case"]].items()):
                    raise ValueError(f"{path}: duplicate, unexpected or incorrect answer {key}")
                expected.remove(key)
                verified += 1
                if row["rep"]:
                    within[key[:3]].append(1000 * row["seconds"])
        if expected:
            raise ValueError(f"missing {len(expected)} timed calls")
        for key, values in within.items():
            results[key].append(median(values))
    print(f"{verified} verified calls on {mode}")
    for key, times in sorted(results.items()):
        print(*key, f"{median(times):.3f} ms", [round(t,3) for t in times])
    return verified


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("threads", type=int)
    p.add_argument("mode", choices=["cpu", "t4"])
    args = p.parse_args()
    check(args.folder, args.threads, args.mode)
