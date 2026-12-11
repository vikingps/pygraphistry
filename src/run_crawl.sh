#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin=${CRAWL_PYTHON:-.venv/bin/python}
tag=${1:?run tag required}
shift
mkdir -p evidence
if [[ -e "evidence/$tag.jsonl" ]]; then echo 'Run tag already exists' >&2; exit 2; fi
"$python_bin" src/bench.py --out "evidence/$tag.jsonl" "$@" >"evidence/$tag.log" 2>&1 || { code=$?; echo "$code" >"evidence/$tag.exit"; exit "$code"; }
echo 0 >"evidence/$tag.exit"
