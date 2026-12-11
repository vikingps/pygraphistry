# Independent crawl reference

The reference accepts the publisher's immutable BVGraph and original gzip URL stream, plus the predeclared case JSON. It reads no experimental topology, offsets, decoder, query implementation or generated property table. The common input decoder is WebGraph 3.6.12. Publisher checksums establish source identity. This cannot independently detect defects in the common upstream BVGraph codec.

```sh
bash src/oracle.sh --self-test
bash src/oracle.sh --graph-only
bash src/oracle.sh
```

The self-test encodes a small ASCII graph with WebGraph and checks against handwritten rows, including a self edge, a cycle, a dangling seed, overlapping first- and second-layer reachability, non-UTF8 URL bytes, empty URL payloads and complete empty output. A separate literal test uses a relationship ordinal above 2³². A graph-only run checkpoints the selected physical lists and graph-derived results. The URL phase verifies the original binary stream, reads it sequentially once and emits the final ordered hashes. The checkpoint is reusable if the graph identities, query definitions and both reference programs match its receipt. The `--graph-only` and full invocations recheck publisher file identity before using a checkpoint.

The two graph passes traverse all source nodes in physical order with `BVGraph.loadOffline`. The first extracts the canonical successors of the predeclared roots, computes each source's 64-bit global first-arc ordinal from cumulative outdegrees and accumulates an independent census across all arcs. The second handles any previously unselected source reachable on the required second frontier. A seed participates in the returned graph when it witnesses a traversed edge; a reachable dangling target still participates as a destination. A first-layer source that already contributed edges does not expand twice. Directed relationships appear once per physical ordinal, in input order. This dataset contains unique ordered successor IDs per source, and all endpoints exist. The reference covers the bound, forward one- and two-hop query shapes used in the campaign.

The node result is the ascending physical node ID and the corresponding raw URL bytes with the terminating LF removed. SHA-256 consumes little-endian Int32 node IDs, followed by all little-endian Int32 binary offsets starting at zero and ending at the total byte count, followed by concatenated URL bytes. Thus an empty node table hashes four zero bytes. The edge result hashes all little-endian UInt64 ordinals, then all little-endian Int32 source values, then all little-endian Int32 destination values. Its empty result hashes zero bytes. Counts accompany both hashes. The graph has no additional published per-arc property.

`evidence/oracle.json` has one record per case with node and edge counts and both ordered hashes. `evidence/census-oracle.json` records the independent whole-graph arc count, sum of destination IDs and number of self edges. A timed attempt is eligible for reporting only if all four case fields match the corresponding oracle record. A census reduction compares all three totals. First-use, preparation and resident timings each require separate attribution. The dangling case completes on the host before launching an adjacency kernel.

The matched CPU/GPU probe returns Arrow tables, uses bound integer node IDs and generates relationship IDs from physical ordinals. The bounded GFQL implementation also checks deadlines, cancellation, general typed input bindings and ambiguous relationship identities on input formats that permit them. This crawl's source and result guarantees narrow the applicable contract. None of the timing arms exercises typed ontology lowering or arbitrary-property joins.
