#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build evidence
tools/jdk/bin/javac -cp "$(cat build/classpath)" -d build src/Oracle.java
python_bin=.venv/bin/python
if [[ ! -x "$python_bin" ]]; then python_bin=python3; fi
exec "$python_bin" src/oracle.py "$@"
