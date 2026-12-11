**[Measured results and verification](RESULTS.md)** · Run `python3 verify.py` here with no data downloads.

# Ordered graph queries on UK-2007-05

Standalone research harness for a real web crawl with 105,896,555 pages and 3,738,733,648 directed links. This branch runs independently of the GFQL package. For the recorded calls, verification script and measured results see [the evidence branch](https://github.com/vikingps/pygraphistry/tree/research/gfql-uk-crawl-evidence).

**Physical order.** The input is a source-ordered graph with ascending, distinct destinations within a source. It has no separate edge-property table. Relationship IDs are UInt64 physical ordinals in this immutable snapshot. The only user property is each node's original URL, stored in node order. Results contain ascending Int32 page IDs with complete binary URLs and ascending UInt64 relationship IDs with both directed Int32 endpoints. Unsuccessful isolated seeds contribute no rows. The full-result path returns both Arrow tables to the host before stopping the timer. No URL predicate, arbitrary external edge identity, multigraph generalization or production API is implied.

## Quick host check

Use Bash, x86-64 Linux, GCC with OpenMP, zlib headers, curl, tar, coreutils and Python 3.12.16. The original native host used GCC 16.2.1. Compile locally because the decoders select host instructions. The fixture needs no crawl or GPU.

```bash
git clone --depth 1 --branch research/gfql-uk-crawl https://github.com/vikingps/pygraphistry.git uk-crawl
cd uk-crawl
uv venv --python 3.12.16 .venv
uv pip install --python .venv/bin/python -r requirements-cpu.txt
.venv/bin/python src/portable_smoke.py
```

The six commands compile the native components and exercise handwritten complete answers, malformed inputs, binary URL reconstruction and a checked packed census. A second independent graph test runs via `bash src/setup.sh` and `bash src/oracle.sh --self-test`. The setup script installs the checksum-verified x86-64 Temurin JDK 17.0.21.1+2 and Maven 3.9.9 in this checkout and resolves WebGraph 3.6.12.

## Full reproduction

Use a fresh clone per host with **85 GiB free disk**, including a 21 GiB reserve. A high-memory T4 host with eight logical CPUs and 51 GiB RAM ran the final comparison. For the device run use the following environment **instead of the CPU environment**. The measured T4 ran Linux, driver 580.82.07, CUDA 13, GCC 13.3, CuPy 14.2.0 and Python 3.13.18. The exact runtime and compiler wheel versions are pinned. A compatible driver and sufficient available VRAM are required.

```bash
uv venv --python 3.13.18 .venv
uv pip install --python .venv/bin/python -r requirements-t4.txt
.venv/bin/python -c 'import cupy as cp; assert int(cp.arange(8).sum()) == 28; cp.cuda.runtime.deviceSynchronize(); print(cp.cuda.runtime.getDeviceProperties(0)["name"])'
```

On either host run the following from the checkout root.

```bash
bash prepare.sh
export OPENBLAS_NUM_THREADS=1
# Pick one command. For the CPU host
bash run.sh cpu 14
# On the T4 host
# bash run.sh t4 8
```

Preparation downloads the paired publisher files with verified hashes, constructs raw and compressed adjacency and URL indexes, generates deterministic seeds and recomputes answers directly from BVGraph and the gzip URL stream. It compares them to the [recorded reference hashes](reference/holdout-oracle.json). Both preparation and the separate oracle use the same upstream BVGraph input decoder. See [the independent verification contract](reference/oracle-method.md). If the HTTP mirror is unavailable, place the five originals from the [publisher](https://law.di.unimi.it/webdata/uk-2007-05/) under `data/` using [these filenames and hashes](reference/SHA256SUMS). Use the URL list in graph order.

`run.sh` checks the held-out matrix in three fresh processes. Pass zero records first exposure. The next two passes rotate four new frontiers within each physical method. Consecutive controls use one first call and three following calls. The checker prints median milliseconds and the three process medians after checking counts, complete value and offset hashes, and the expected keys. Output goes under `evidence/cpu` or `evidence/t4`. The laptop compact and consecutive supplements originally ran in separate processes. The wrapper runs them after each process's primary arms as on the final T4. Retain the initial layout and thread count when resuming. A completed process has an `.ok` marker. For an interrupted process move its partial files to a separate directory before restarting the same command.

## Other experiments

For the original eight one- and two-hop cases on the 2-vCPU T4, run the following in the T4 environment. Use one machine at a time for comparative timings. CPU controls use `--methods raw packed` and omit `--gpu`. The census accepts `--cpu-only`.

```bash
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1
for i in 1 2 3; do
  bash src/run_crawl.sh q$i --methods raw packed gpu window --threads 2 --repeats 3
done
python src/validate.py evidence/q{1,2,3}.jsonl --oracle evidence/oracle.json --methods raw packed gpu window --repeats 3 --out evidence/query-summary.json
python src/pressure.py --gpu --out evidence/pressure.json
python src/census_campaign.py --workers 2 --repeats 3 --output evidence/census
for i in 1 2 3; do
  order=grouped
  if [[ $i == 1 ]]; then order=mixed; fi
  python src/properties.py --gpu --threads 2 --reps 3 --schedule "$order" --out "evidence/props$i.jsonl"
done
python src/validate.py evidence/props{1,2,3}.jsonl --oracle evidence/oracle.json --methods raw+plain raw+host packed+host gpu+host gpu+device raw+device --repeats 3 --out evidence/placement-summary.json
python src/event_probe.py --out evidence/event-probe.jsonl
for i in 1 2 3; do
  python src/witness.py --gpu --threads 2 --reps 3 --out "evidence/witness-$i.jsonl"
done
python src/validate_witness.py --gpu evidence/witness-{1,2,3}.jsonl --out evidence/witness-summary.json
python src/resident_cpu.py --threads 2 --out evidence/residency.jsonl
```

The optional `bash src/profile_counters.sh` uses Nsight Compute 2025.3.1, CUDA profiling permission and the prepared T4 environment. It runs separately from latency measurements. Check the individual exit files and application digests. First exposure depends on access order and file cache. Timings exclude hash verification, setup, persistent index construction and one-time uploads. The 1 MiB window describes a query arena, excluding the context, output, host state and any other resident arm. The resident encodings occupy 14.27 GB together. A full-graph census visits every arc and returns three integers. A selective traversal visits only admitted source lists.

## Data and prior work

The [Laboratory for Web Algorithmics](https://law.di.unimi.it/datasets.php) provides the UK-2007-05 data. Credit for the source representation and ordering goes to Paolo Boldi and Sebastiano Vigna, *The WebGraph Framework I: Compression Techniques*, WWW 2004, pp. 595–601, and Paolo Boldi, Marco Rosa, Massimo Santini and Sebastiano Vigna, *Layered Label Propagation: A MultiResolution Coordinate-Free Ordering for Compressing Social Networks*, WWW 2011, pp. 587–596. [Methods and source references](literature/LANDSCAPE.md) · [Separate property-reader experiment](literature/LOCATORS.md)
