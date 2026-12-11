# Relationship lookup when adjacency carries an ordinal

Host-side I/O diagnostic. All 24 result tables matched an independent deterministic generator, including unsigned 64-bit IDs above 2^63, direction, parallel edges, edge types, nullable signed ranks and binary property contents. This experiment isolates the relationship-table reader. It does not execute a complete GFQL hop or measure latency, storage-device traffic or GPU performance.

Each local Zstandard Parquet file contains 32,768 edges in 32 groups. The narrow table uses five columns. The wide table adds a nullable 192-byte pseudorandom property. Two layouts use identical logical records and either ordered or permuted IDs. The contiguous-ID workload selects the same eight records across layouts. The group-spread workload chooses one record from each physical group in each layout. It is a layout stress control, so the actual ID set differs between layouts. All three algorithms within each cell return identical complete rows ordered by unsigned relationship ID.

The eager reader uses ID min/max to reject impossible groups then reads all requested properties in candidate groups. The two-stage reader pays a narrow ID-only pass over candidate groups, then reads full records only in groups with matches. It reads the ID column a second time when materializing the records. The known-locator reader starts with row positions, groups the requests and gathers. Its result is an upper bound on the incremental I/O savings of making a locator available. Each open incurred a 65,536-byte library footer read included in the totals. The experiment counts bytes returned by the file object's read method. OS page-cache hits and actual disk reads lie below this layer.

| Schema and layout | Query | Eager bytes | ID then gather bytes | Known locator bytes | Payload groups, eager / locator |
|---|---|---:|---:|---:|---:|
| Narrow, ordered | 8 contiguous IDs | 67,338 | 68,479 | 67,338 | 1 / 1 |
| Narrow, permuted | Same 8 IDs | 265,918 | 184,755 | 115,611 | 32 / 8 |
| Wide, ordered | 8 contiguous IDs | 239,995 | 241,136 | 239,995 | 1 / 1 |
| Wide, permuted | Same 8 IDs | 5,789,947 | 1,564,103 | 1,494,959 | 32 / 8 |
| Wide, ordered | 1 per group | 5,647,619 | 5,685,437 | 5,647,619 | 32 / 32 |
| Wide, permuted | 1 per group | 5,789,947 | 5,859,091 | 5,789,947 | 32 / 32 |

On permuted wide properties the two-stage reader removes most of the wasted reads. Giving that reader a precomputed locator saves a further 69,144 bytes (4.4%). With ordered sparse IDs, min/max pruning already matches the locator. With one hit in each group, even 32 exact physical locators still require reading every property group for this row-group reader. Page-level readers and aligned property zones could shift that boundary. Source indexing and property indexing are independent phenomena.

For G equally sized groups and k independent uniformly sampled physical positions with replacement, the expected groups touched is G[1 − (1 − 1/G)^k]. At k = G, coverage tends to 63.2% as G grows. For sampling distinct rows without replacement from a file with N rows and n_j rows in group j, expected touched groups are the sum over j of 1 − C(N − n_j, k)/C(N, k). These estimates describe physical hit coverage. Correlated adjacency order can produce substantially lower or higher coverage. Count actual touched groups before using the model.

## Reproduce

Run from this directory using a Python environment with PyArrow 25.0.1. The inputs are generated deterministically and temporary files are removed after each layout. The lookup-only code gives the locator reader its position map directly and charges neither map construction nor an inserted ordinal column. Production comparison must count either cost if required.

```sh
python -m venv /tmp/gfql-ordinal-reader
/tmp/gfql-ordinal-reader/bin/python -m pip install pyarrow==25.0.1
/tmp/gfql-ordinal-reader/bin/python locator_probe.py /tmp/gfql-locator-results.json
cmp locator_receipts.json /tmp/gfql-locator-results.json
```

[Raw measurements and Arrow IPC result hashes](locator_receipts.json) · [Implementation](locator_probe.py)
