#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
device=${1:?cpu or t4}
threads=${2:-$(nproc)}
if (( threads < 2 )); then echo 'Use at least two workers to distinguish the serial control.' >&2; exit 2; fi
export OPENBLAS_NUM_THREADS=1
export PATH="$PWD/.venv/bin:$PATH"
methods=(raw packed)
flags=()
if [[ "$device" == t4 ]]; then
    methods+=(gpu window)
    flags+=(--gpu)
elif [[ "$device" != cpu ]]; then
    exit 2
fi
mkdir -p "evidence/$device"
python src/preflight.py --methods "${methods[@]}"
python src/property_preflight.py "${flags[@]}"
for i in 1 2 3; do
    out="evidence/$device/holdout-$i.jsonl"
    if [[ ! -e "$out.ok" ]]; then
        python src/holdout.py "${flags[@]}" --immediate --compact-controls --process "$i" --threads "$threads" --out "$out"
        touch "$out.ok"
    fi
done
python src/check_holdout.py "evidence/$device" "$threads" "$device"
