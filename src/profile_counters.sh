#!/usr/bin/env bash
# Run separately after the latency campaign. Retain permission and capacity failures.
set -eu
cd "$(dirname "$0")/.."
out=evidence/counters
mkdir -p "$out"
python_bin=${CRAWL_PYTHON:-.venv/bin/python}
# Populate the matched CPU working set after the latency matrices have finished.
set +e
timeout 200 "$python_bin" src/anonymous_census.py --threads "$(nproc)" --out "$out/host-anonymous.jsonl" >"$out/host-anonymous.log" 2>&1
echo "$?" >"$out/host-anonymous.exit"
set -e
ncu --version >"$out/version.txt"
common=(--csv --page raw --cache-control none --clock-control none --metrics dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum --kernel-name-base function)
sum=$("$python_bin" -c "import json;print(json.load(open('evidence/census-oracle.json'))['sum_dst'])")
set +e
# Matched uninstrumented device control on the current host for the resident CPU census.
timeout 155 "$python_bin" src/census.py --layout packed --backend resident --repeats 3 --expected-sum "$sum" >"$out/resident-gpu.jsonl" 2>"$out/resident-gpu.log"
echo "$?" >"$out/resident-gpu.exit"
timeout 170 ncu "${common[@]}" --kernel-name census --launch-count 1 --log-file "$out/census.csv" "$python_bin" src/census.py --layout packed --backend resident --repeats 1 --expected-sum "$sum" >"$out/census.log" 2>&1
rc=$?
echo "$rc" >"$out/census.exit"
if [[ "$rc" != 0 ]] && grep -Eqi 'ERR_NVGPUCTRPERM|insufficient privilege' "$out/census.csv" "$out/census.log" 2>/dev/null; then
  echo 'Permission diagnostic prevents further profiling' >"$out/hop.skipped"
else
  timeout 200 ncu "${common[@]}" --kernel-name 'regex:^(gather|urls)$' --launch-count 2 --log-file "$out/hop.csv" "$python_bin" src/profile_one_hop.py >"$out/hop.log" 2>&1
  echo "$?" >"$out/hop.exit"
fi
echo 0 >"$out/complete.exit"
