# A whole-crawl topology census

**Question.** Can a single T4 visit every real hyperlink and return a small exact aggregate faster than an optimized CPU on the same host? This workload deliberately removes property retrieval. It gives the strongest case for accelerator-side reduction followed by a tiny result. It is distinct from a GFQL query returning nodes, edges and properties. Dense expansion may have very different costs.

The input is the directed LAW UK May 2007 crawl. Check the publisher's compressed-file checksum and expand the verified stream using the package's converter. The three answers are arc count, sum of destination identities (unsigned 64-bit) and number of self-links. The publisher independently gives 105,896,555 nodes, 3,738,733,648 arcs and 21,563,679 self-links. Every trial must also match a separate scan directly through the original BVGraph decoder, which returned destination sum 203,551,888,086,358,557, the same publisher arc and self-link counts, and used neither raw CSR nor the experimental packer. The sum provides an independent aggregate check. It is not a proof of equality of every possible ordered answer. [Independent census receipt](../reference/census-oracle.json) [Original graph](https://law.di.unimi.it/webdata/uk-2007-05/) · [Publisher's statistics](https://data.law.di.unimi.it/webdata/uk-2007-05/uk-2007-05.stats)

Both representations have a 64-bit offset table identifying each source. Raw CSR uses contiguous 32-bit destination IDs. Packed adjacency groups up to 32 neighbors per source, with 2-bit width controls and byte-packed values. The first destination in each group is absolute. Subsequent values are positive deltas. A second 64-bit source directory locates group data in the packed file. These are new physical representations built from the publisher's BVGraph. Report original, raw, packed and resident totals separately.

The host raw implementation uses OpenMP source ranges and a SIMD reduction over contiguous IDs. For packed input, supported x86 CPUs use a 256-entry four-integer shuffle table, vector prefix sums and 64-bit reductions. A scalar implementation allows a portability check. The CUDA implementation assigns one warp to each source in a grid-stride loop. Warp prefix sums recover variable-width offsets and actual destination IDs. Only per-warp aggregate partials are kept. A second device reduction returns 24 bytes per shard. The GPU trial waits for delivery of its final three counters. No method materializes an edge list in the output or consults stored degrees to derive the destination sum or self-loop count. Group-varint, SIMD control-byte decoding and compression for parallel traversal have established precedents; this implementation uses the experiment's own per-source restart format. [Stream VByte](https://arxiv.org/abs/1709.08990) · [Ligra+](https://jshun.csail.mit.edu/ligra%2B.pdf)

**Memory and comparison.** The resident test allocates one device slab large enough for both directories and packed adjacency, and uploads it before the scan. Setup and upload bytes are recorded separately. The streamed tests reuse one 128 MiB device slab and send adjacent source ranges with a directory slice per shard. A bounded 8 MiB synchronous pageable copy is used for both residency modes. This is a single-stream, non-overlapped baseline with CUDA-controlled staging. The measured elapsed interval includes upload on streamed runs and skips the one-time upload on resident runs. For a one-off resident comparison add setup. A matched prepared-CPU scan uses file-backed memory maps and all available assigned CPUs. Large files can exceed available host cache. Fault counts and process high-water RSS are recorded per process; the latter includes touched file-backed pages. The benchmark does not flush global caches. Successive calls within each process are immediate repeats. A latency from a previously cached process is not a cold-boot measurement.

## Reproduce

Use an x86 Linux C++ compiler with OpenMP, Python 3, NumPy and, on CUDA hosts, the matching CuPy installation. Source and layout preparation instructions are in the research package. On a host where original data and both layouts already exist, run from the package root. Choose a fresh evidence directory when input or version differs; the campaign resumes completed rows after interruption.

```sh
python src/census.py --self-test --layout raw --backend cpu --workers 2 --repeats 1
python src/census.py --self-test --layout packed --backend cpu --workers 2 --repeats 1
python src/census.py --self-test --layout packed --backend stream --repeats 1
python src/census.py --self-test --layout packed --backend resident --repeats 1
python src/census_campaign.py --output evidence/topology-census --repeats 3
# Separate CPU-only host
python src/census_campaign.py --output evidence/topology-census-host --repeats 3 --cpu-only
```
