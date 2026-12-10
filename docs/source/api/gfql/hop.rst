.. _api-gfql-hop:

GFQL Hop Matcher
==================

Hop is the core primitive behind a single matcher step in chain.

Calling hop directly has performance benefits over calling chain so may be helpful for larger graphs.

For cross-step constraints, use `g.gfql([...], where=[...])` (or the explicit
`Chain(..., where=[...])` form); see :doc:`/gfql/where`.

.. automodule:: graphistry.compute.hop
   :members:
   :undoc-members:
   :show-inheritance:

Opt-in bounded hop over local Parquet
--------------------------------------

Pass ``limits=HopLimits(...)`` to use streaming Polars scans for an explicitly
seeded forward hop. Bind both inputs to local Parquet scans and bind an
existing edge identity column.

.. note::

   ``limits``, :class:`~graphistry.compute.gfql.hop_limits.HopLimits`` and
   :class:`~graphistry.compute.gfql.hop_limits.HopLimitError`` are experimental.

.. code-block:: python

    import graphistry
    import polars as pl

    from graphistry.compute.gfql.hop_limits import HopLimits

    graph = (
        graphistry.nodes(pl.scan_parquet("nodes.parquet"), "id")
        .edges(pl.scan_parquet("edges.parquet"), "src", "dst", "edge_id")
    )
    starts = pl.DataFrame({"id": [7, 42]}, schema={"id": pl.Int64})
    subgraph = graph.hop(
        starts, hops=2, engine="polars",
        limits=HopLimits(max_nodes=20_000, max_edges=50_000),
    )

This path accepts positive finite ``hops`` with the other traversal options at
their defaults. Starts must be an eager Polars DataFrame. The node binding,
seed column and both endpoint columns must have the same signed or unsigned
32- or 64-bit integer dtype. The edge binding must also use one of these
integer dtypes. Node and edge identities must each be stable, unique and
non-null. Duplicate starts are allowed. Unknown or null starts are ignored,
and empty starts return empty frames with the input schemas. Edges with
missing endpoints do not participate. Self-loops and parallel edges with
distinct identities are preserved, along with properties of the final
subgraph. Outputs are eager Polars frames.

Bind direct local ``polars.scan_parquet()`` inputs. Multi-file and Hive scans
require consistent schemas and globally unique identities within each table.
Keep the files and directory membership fixed across schema resolution,
frontier expansion and property retrieval. Arbitrary lazy plans, including
joins, sorts, Python UDFs and remote scans, are outside the supported contract.
Supplying the limits asserts these preconditions. GFQL checks binding schemas
and encountered identity conflicts. A LazyFrame does not provide a stable
public way to verify scan provenance or snapshot consistency. Missing or
unreadable files can fail when Polars opens them. A same-ID file replacement
can go undetected. Clustering by endpoint or identity can help native pruning.

The CPU route requires the optional Polars backend (version 1.29 or newer).
Install it with ``pip install "graphistry[polars]"``. The experimental GPU
route additionally requires ``cudf_polars`` and an explicit
``engine="polars-gpu"`` with ``HopLimits(enable_gpu=True)``. GPU collection
raises for unsupported plan nodes instead of falling back to CPU. Both routes
raise ``NotImplementedError`` for unsupported query shapes and index modes.
Calls without ``limits`` use ordinary GFQL. This lets callers choose the
ordinary route when the full graph fits in memory. An explicitly opted-in
query never retries eagerly after a decline.

The CPU Parquet route uses the version-stable membership helper. On the tested
Polars 1.44.2 / cudf-polars 26.10.02 stack, the GPU route uses
``col.is_in(pl.lit(ids).implode())`` alongside the same range predicate. The
eager List-Series form ``col.is_in([Series])`` declines on that stack and is
pinned by the GPU tests. Other unsupported plan nodes raise; use the CPU
Polars route when a GPU query declines.

Resource checks
~~~~~~~~~~~~~~~

- ``max_hops`` limits the requested hop count. ``max_nodes`` limits raw seed
  rows, node lookup matches and the retained node set. Duplicate seeds count
  toward the raw seed limit.
- ``max_edges`` limits candidate rows per hop before destination validation
  and retained edge identities across hops. A dense hop can be declined even
  if endpoint validation would leave a small result.
- Filtered scans use a one-row overflow probe. These limits describe row
  counts for the collected frames and do not bound scan I/O. Polars may read
  or buffer more rows while evaluating the plan. As later hop frontiers span
  more of the identity range, even clustered inputs can require scanning most
  of a file.
- ``max_result_bytes`` caps the sum of Polars' estimated sizes for the two
  output frames. Each check follows property collection, so a wide value can
  allocate more memory than this limit before the check. The estimate covers
  frame data and does not bound process RSS or scan buffers.
- ``timeout_seconds`` and an optional ``threading.Event`` are cooperative.
  They are checked before scanning, between schema reads and collections,
  and before returning the graph. They cannot interrupt a running Polars
  operation. Use external process isolation for hard enforcement.

Resource declines raise :class:`~graphistry.compute.gfql.hop_limits.HopLimitError`.
Cancellation raises
``concurrent.futures.CancelledError``. A decline or reader failure returns
no partial graph and leaves the input bindings intact.

.. autoclass:: graphistry.compute.gfql.hop_limits.HopLimits

.. autoclass:: graphistry.compute.gfql.hop_limits.HopLimitError

Prepared forward adjacency
~~~~~~~~~~~~~~~~~~~~~~~~~~

The internal Parquet reader can attach a global compressed sparse row (CSR)
index for forward hops. A prepared hop reads outgoing edges by source ID and
returns them in the original file order. When a gather exceeds its workspace
allowance, the hop continues with a bounded scan. Node properties and uncovered
edge properties still use the native reader. Ordinary LazyFrame inputs use
bounded scans.

Preparation requires PyArrow 14.0.1 or newer, flat schemas, unique non-null
node and edge IDs, and endpoints present in the node files. Edge ID and
endpoint columns must omit Parquet page indexes. Large sources require edges
ordered by source and strictly increasing edge IDs when their respective
sorting buffers would exceed the preparation allowance. Preparation holds
node-sized arrays in memory and writes the index to a new directory.

The private builder's keyword-only ``destination_workspace_bytes`` controls
additional scratch space for checking destination IDs. Its default is zero.
For a sufficiently dense ID range, a caller can supply a budget for one
boolean per possible ID and batch indexing scratch. The table includes
holes, so an ID inside the range must still correspond to a node.
Sparse ranges, insufficient budgets, and allocation failures use sorted
membership checks on each decoded batch. The same payloads and physical
row order are produced by both routes. The allowance covers the optional
lookup only. Node arrays, batch decoding and output buffers have their own
memory costs. To reproduce the opt-in construction setting used on Wikipedia,
replace the preparation call in the example below with
``_prepare_csr(source, directory, destination_workspace_bytes=96 << 20)``.
This permits up to 96 MiB of extra lookup workspace during preparation.
Traversal uses the same index layout with either setting.

Keep the ordered Parquet files and index files immutable from preparation
through the last query. Open the index with the digest from the trusted
builder. Opening reads and verifies the entire index. Each query checks file
metadata and owns its read-only mappings. A detected change raises an error.
Metadata can miss in-place writes. Graph copies can share the index while
their frames and topology bindings match.

Developer preview
^^^^^^^^^^^^^^^^^

The following example uses private Python interfaces for this release candidate.
Run it with the matching wheel. The file tuples specify physical row order.
Keep the builder's expected digest separately when opening in another process.

.. code-block:: python

    from pathlib import Path
    from tempfile import TemporaryDirectory

    import graphistry
    import polars as pl
    import pyarrow.parquet as pq

    from graphistry.compute.gfql.hop_limits import HopLimits
    from graphistry.compute.gfql.index.api import index_trace
    from graphistry.compute.gfql.lazy.engine.polars.parquet_source import (
        _ParquetRead, _bind_parquet,
    )
    from graphistry.compute.gfql.lazy.engine.polars.prepared_csr import (
        _PreparedCSR, _prepare_csr,
    )

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        nodes, edges = root / "nodes.parquet", root / "edges.parquet"
        pq.write_table(pl.DataFrame({"id": [2, 1, 3]}).to_arrow(), nodes)
        pq.write_table(pl.DataFrame({
            "src": [1, 1, 1], "dst": [2, 1, 2], "eid": [20, 10, 30],
        }).to_arrow(), edges)
        source = _ParquetRead((nodes,), (edges,), "id", "src", "dst", "eid")
        directory = root / "forward"
        expected_digest = _prepare_csr(source, directory)
        receipt = _PreparedCSR(source, directory, expected_digest)
        graph = _bind_parquet(graphistry.bind(), source, csr=receipt)
        starts = pl.DataFrame({"id": [1]})
        for budget, expect_gather in ((1 << 20, True), (128, False)):
            with index_trace() as events:
                result = graph.hop(starts, hops=1, engine="polars",
                                   limits=HopLimits(max_result_bytes=budget))
            assert result._nodes["id"].to_list() == [2, 1]
            assert result._edges["eid"].to_list() == [20, 10, 30]
            assert [event["served"] for event in events
                    if event["seam"] == "prepared_parquet_csr"] == [expect_gather]

The first call gathers from the index. In the second call the same ordered
result fits the smaller output budget, and the reader scans because the
gather's temporary arrays would exceed the allowance. Opening requires the
original source identity and the expected native digest.
