# UK-2007-05 measurements

This checkout includes all the code from [the harness revision](https://github.com/vikingps/pygraphistry/commit/59bb201b3d0d4a67d8b8afbf4b7fa78f846e482d). Run the following in an empty directory.

```bash
git clone --depth 1 --branch research/gfql-uk-crawl-evidence https://github.com/vikingps/pygraphistry.git uk-results
cd uk-results
python3 verify.py
```

The last line should report 3,284 verified complete calls and 30 separate census trials. This checks coverage of the timed matrix, row counts and ordered SHA-256 digests against the [source oracle](reference/oracle-method.md). It does not re-execute the queries. To reconstruct the answers and measure new timings follow [the full workflow](README.md#full-reproduction).

## What was measured

A single T4 with 15,637,086,208 visible device bytes and an eight-vCPU host with 51 GiB RAM ran the held-out comparison. The 3,738,733,648-edge crawl has sorted adjacency lists in source order. There is no edge payload beyond directed endpoints and a snapshot ordinal. Every returned node has its original URL. The raw adjacency, offsets and URL table require 28.53 GB, with 14.27 GB needed for their compact resident counterparts. The compact representation fits on this device. These are selective queries returning host Arrow tables.

| Held-out one-hop frontier | Full T4 path, ms | Fastest CPU-only path on same host, ms |
| --- | ---: | ---: |
| Scattered, 32,768 | 40.29 | 49.44 |
| Contiguous, 8,192 | 5.96 | 5.55 |

Times are medians of three process medians of two rotating repeats, excluding pass zero. For 32,768 seeds the process medians spanned 39.45–42.61 ms on T4 and 47.68–55.15 ms for the best CPU method. Consecutive repeats gave 40.88 and 47.36 ms. The output contained 1,169,949 relationships and 693,683 distinct pages totaling 82,560,856 bytes. Independent stage medians were 9.24 ms for admission, 1.85 ms for adjacency and destination return, 4.32 ms for edge columns and distinct nodes and 25.24 ms for URLs and return. Stage medians need not sum to the total.

Each process also spent 3.80–3.94 seconds on device initialization and upload. The held-out host built the graph indexes in 161.59 s and additionally packed the URLs in 27.81 s. Downloads, plain URL preparation, source checks, startup and device setup are outside the query timings. File cache and previous method order affect first exposure. The small number of processes limits inference.

A different query visits every link, summing destinations and counting links and self-loops. The packed resident reduction took about 0.324 s versus 1.075 s on the prefaulted eight-vCPU control. On the two-vCPU host, streaming the packed input through a 128 MiB slab took 14.32 s on first exposure and about 2 s on repeats. In a separate profiling run, 7.15 GB of packed topology incurred 43.19 GB of measured device DRAM reads. Stored size alone cannot predict latency. These reductions return three integers.

## Receipt map and limitations

* [Laptop](measurements/laptop) contains the 14-worker and serial CPU runs. [T4](measurements/t4) contains the two-vCPU initial runs. The latter directory's holdout, anonymous CPU control, resident GPU and counter files come from the eight-vCPU replacement host. An interrupted two-vCPU holdout attempt was excluded in full. No samples from that attempt enter this comparison.
* Files beginning with q cover eight cases, including two-hop cases. Property files vary URL placement. Witness files cover six one-hop cases. Serial controls use one worker. To reproduce serial controls use the respective commands in the README with one thread, CPU methods only and distinct output filenames. Holdout files cover the separate four-frontier matrix. The immediate and compact files contain consecutive repeats and compact CPU controls.
* In the prepared T4 environment run `python src/anonymous_census.py --threads 8 --out evidence/anon.jsonl` and `python src/census.py --backend resident --layout packed --repeats 3` for the separate residency comparison. The anonymous copy has its own setup cost. Counter summaries come from the optional instrumented run.
* The files retain reported timings, setup values, counts, hashes, traffic diagnostics and measured failures relevant to interpretation. Hostnames, processor affinity, provider logs and input data are omitted. The 3,284 calls include controls, first exposures and repeats. They are neither 3,284 independent datasets nor 3,284 device queries. The harness makes no speed claim for general property graphs or for production GFQL.
