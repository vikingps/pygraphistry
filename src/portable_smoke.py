"""Rebuild the source-only host fixture in a clean temporary checkout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "bench.py", "preflight.py", "property_preflight.py", "properties.py", "order.py",
    "crawl.cpp", "url_pack.cpp", "witness.cpp", "witness.py", "census.cpp", "census.cu", "census.py",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    commands = [
        ["c++", "-O3", "-std=c++17", "-march=native", "-fopenmp", "-shared", "-fPIC", "src/crawl.cpp", "-o", "build/crawl.so"],
        ["c++", "-O3", "-std=c++17", "src/url_pack.cpp", "-o", "build/url_pack"],
        ["c++", "-O3", "-std=c++17", "-march=native", "-shared", "-fPIC", "src/witness.cpp", "-o", "build/witness.so"],
        [sys.executable, "src/preflight.py"], [sys.executable, "src/property_preflight.py"],
        [sys.executable, "src/census.py", "--self-test", "--layout", "packed", "--backend", "cpu", "--workers", "2", "--repeats", "1"],
    ]
    checks = []
    with tempfile.TemporaryDirectory() as tmp:
        where = Path(tmp)
        (where / "src").mkdir()
        (where / "build").mkdir()
        for name in FILES:
            shutil.copyfile(ROOT / "src" / name, where / "src" / name)
        for command in commands:
            run = subprocess.run(command, cwd=where, env=env, text=True, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, check=True)
            checks.append({"command": ["python" if x == sys.executable else x for x in command],
                           "exit": run.returncode, "stdout": run.stdout.strip()})
    receipt = {"scope": "temporary source-only host build and handwritten fixtures",
               "python": platform.python_version(), "compiler": subprocess.check_output(["c++", "--version"], text=True).splitlines()[0],
               "source_sha256": {n: hashlib.sha256((ROOT/"src"/n).read_bytes()).hexdigest() for n in FILES},
               "checks": checks}
    if args.out:
        with args.out.open("x") as output:
            json.dump(receipt, output, indent=2)
    print(f"{len(checks)} portable host build and fixture commands passed")


if __name__ == "__main__":
    main()
