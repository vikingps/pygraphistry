from concurrent.futures import CancelledError
from dataclasses import replace
from pathlib import Path
from threading import Event

import pytest

import graphistry
from graphistry.compute.gfql.hop_limits import HopLimitError, HopLimits
from graphistry.compute.gfql.lazy.engine.polars.parquet_source import _bind_parquet, _bound_parquet, _ParquetRead
from graphistry.compute.gfql.lazy.engine.polars.prepared_csr import _prepare_csr, _PreparedCSR
from graphistry.compute.gfql.index.api import index_trace

pl = pytest.importorskip("polars", minversion="1.29")
pytest.importorskip("pyarrow", minversion="14.0.1")
from polars.testing import assert_frame_equal
import pyarrow.parquet as pq


def _write(tmp_path, dtype=pl.Int64, properties=False):
    low = 2**63 + 8 if dtype == pl.UInt64 else -3 if dtype in (pl.Int32, pl.Int64) else 3
    read = _ParquetRead((tmp_path / "z.nodes", tmp_path / "a.nodes"),
                        (tmp_path / "z.edges", tmp_path / "a.edges"), "id", "from", "to", "id", ("ds", "1"))
    nodes = pl.DataFrame({"id": pl.Series([low + i for i in [2, 0, 4, 1, 3]], dtype=dtype),
                          "label": ["two", "zero", None, "one", "three"]})
    edges = pl.DataFrame({"to": pl.Series([low + i for i in [2, 0, 1, 1, 0, 3]], dtype=dtype),
                          "id": pl.Series([2**63 + i for i in [8, 3, 6, 0, 1, 9]], dtype=pl.UInt64),
                          "from": pl.Series([low + i for i in [1, 0, 0, 0, 2, 3]], dtype=dtype)})
    if properties:
        edges = edges.with_columns(pl.Series("parquet_row", ["b", "a", None, "c", "d", "e"]),
                                   pl.Series("value", [1.5, float("nan"), None, 3.5, 5.5, 0.]))
    for files, frame in ((read.node_files, nodes), (read.edge_files, edges)):
        for file, part in zip(files, (frame[:2], frame[2:])):
            pq.write_table(part.to_arrow(), file, row_group_size=1)
    return read, nodes, edges, low


def _prepare(read):
    directory = read.node_files[0].parent / "index"
    digest = _prepare_csr(read, directory)
    return _PreparedCSR(read, directory, digest)


def _hop(graph, seeds, **opts):
    return graph.hop(seeds, hops=opts.pop("hops", 2), engine="polars", limits=HopLimits(**opts))


@pytest.mark.parametrize("dtype", [pl.Int32, pl.UInt32, pl.Int64, pl.UInt64])
@pytest.mark.parametrize("properties", [False, True])
def test_ordered_csr_output(tmp_path, dtype, properties):
    read, nodes, edges, low = _write(tmp_path, dtype, properties)
    graph = _bind_parquet(graphistry.bind(), read, csr=_prepare(read))
    seeds = pl.Series("id", [low, low, low + 4, None, low + 10], dtype=dtype).to_frame()
    actual = _hop(graph, seeds)
    assert_frame_equal(actual._nodes, nodes[[0, 1, 3]])
    expected_edges = edges[:4]
    if properties:
        expected_edges = expected_edges.with_columns(pl.col("value").fill_nan(None))
    assert_frame_equal(actual._edges, expected_edges)
    ordinary = _hop(_bind_parquet(graphistry.bind(), read), seeds)
    assert_frame_equal(actual._edges, ordinary._edges)
    assert _bound_parquet(actual) is None
    assert _bound_parquet(graph.bind(point_color="label")).csr is _bound_parquet(graph).csr
    assert _bound_parquet(graph.bind(source="to")) is None
    assert _bound_parquet(graph.edges(edges)) is None
    empty = _hop(graph, nodes[2:3].select("id"))
    assert_frame_equal(empty._edges, edges.clear())


@pytest.mark.route_engaged("prepared-parquet-csr")
def test_csr_serves_without_adjacency_scan(tmp_path, monkeypatch):
    from graphistry.compute.gfql.lazy.engine.polars import hop_parquet

    read, nodes, _, _ = _write(tmp_path)
    graph = _bind_parquet(graphistry.bind(), read, csr=_prepare(read))
    original = hop_parquet._bounded_scan
    def no_adjacency(plan, rows, reason, *args):
        assert reason != "max_edges in frontier scan"
        return original(plan, rows, reason, *args)
    monkeypatch.setattr(hop_parquet, "_bounded_scan", no_adjacency)
    with index_trace() as trace:
        assert _hop(graph, nodes[1:2].select("id"))._edges.height == 4
    assert len([step for step in trace if step["seam"] == "prepared_parquet_csr" and step["served"]]) == 2


def test_csr_limits_match_native(tmp_path):
    read, nodes, _, _ = _write(tmp_path)
    ordinary = _bind_parquet(graphistry.bind(), read)
    graph = _bind_parquet(graphistry.bind(), read, csr=_prepare(read))
    seeds = nodes[1:2].select("id")
    size = _hop(ordinary, seeds)
    limit = size._nodes.estimated_size() + size._edges.estimated_size()
    for opts in (dict(max_edges=2), dict(max_edges=3), dict(max_nodes=2), dict(max_result_bytes=limit - 1)):
        with pytest.raises(HopLimitError) as old:
            _hop(ordinary, seeds, **opts)
        with pytest.raises(HopLimitError) as new:
            _hop(graph, seeds, **opts)
        assert str(old.value) == str(new.value)
    with index_trace() as trace:
        result = _hop(graph, seeds, max_result_bytes=limit, max_edges=4, max_nodes=3)
    assert_frame_equal(result._edges, size._edges)
    assert all(not step.get("served") for step in trace if step.get("seam") == "prepared_parquet_csr")


@pytest.mark.parametrize("column,invalid", [("from", 90), ("to", None), ("id", None), ("id", 2**63 + 8)])
def test_build_rejects_invalid_edge_even_outside_query(tmp_path, column, invalid):
    read, _, edges, _ = _write(tmp_path)
    last = edges[2:].with_columns(pl.Series(column, [*edges[column][2:-1].to_list(), invalid], dtype=edges.schema[column]))
    pq.write_table(last.to_arrow(), read.edge_files[-1])
    with pytest.raises(ValueError):
        _prepare(read)
    assert not (tmp_path / "index").exists()


@pytest.mark.parametrize("bad_node", [None, -3])
def test_invalid_node_identity(tmp_path, bad_node):
    read, nodes, _, _ = _write(tmp_path)
    pq.write_table(nodes[2:].with_columns(pl.Series("id", [1, -2, bad_node], dtype=pl.Int64)).to_arrow(), read.node_files[-1])
    with pytest.raises(ValueError):
        _prepare(read)


@pytest.mark.parametrize("asset", ["vertices", "offsets", "neighbors", "edge_ids", "ordinals"])
def test_same_length_corruption_rejected_at_open_and_query(tmp_path, asset):
    read, nodes, _, _ = _write(tmp_path)
    directory = tmp_path / "index"
    digest = _prepare_csr(read, directory)
    index = _PreparedCSR(read, directory, digest)
    file = directory / asset
    original = file.read_bytes()
    file.write_bytes(bytes([original[0] ^ 1]) + original[1:])
    with pytest.raises(ValueError):
        _PreparedCSR(read, directory, digest)
    with pytest.raises(ValueError):
        _hop(_bind_parquet(graphistry.bind(), read, csr=index), nodes[:1].select("id"))


def test_changed_source_and_failed_preparation_preserve_index(tmp_path):
    read, nodes, _, _ = _write(tmp_path)
    index = _prepare(read)
    with pytest.raises(FileExistsError):
        _prepare_csr(read, index.directory)
    for other in (replace(read, revision=("ds","2")), replace(read, edge_files=tuple(reversed(read.edge_files))),
                  replace(read, source=read.destination, destination=read.source)):
        with pytest.raises(ValueError):
            _bind_parquet(graphistry.bind(), other, csr=index)
    graph = _bind_parquet(graphistry.bind(), read, csr=index)
    pq.write_table(nodes[:2].reverse().to_arrow(), read.node_files[0])
    with pytest.raises(ValueError):
        _hop(graph, nodes[:1].select("id"))


def test_dense_frontier_supernode_and_exact_degree_limit(tmp_path):
    read, _, _, low = _write(tmp_path)
    ids = list(range(low, low + 257))
    pq.write_table(pl.DataFrame({"id": ids[:100]}).to_arrow(), read.node_files[0])
    pq.write_table(pl.DataFrame({"id": ids[100:]}).to_arrow(), read.node_files[1])
    edges = pl.DataFrame({"from": [low] * 256 + ids[1:], "to": ids[1:] + [low] * 256, "id": range(512)})
    for p, f in zip(read.edge_files, (edges[:99], edges[99:])):
        pq.write_table(f.to_arrow(), p)
    graph = _bind_parquet(graphistry.bind(), read, csr=_prepare(read))
    seeds = pl.DataFrame({"id": [low]})
    actual = _hop(graph, seeds, max_edges=512, max_nodes=257)
    assert_frame_equal(actual._edges, edges)
    assert actual._nodes.height == 257
    for limit in (255, 511):
        with pytest.raises(HopLimitError):
            _hop(graph, seeds, max_edges=limit)


def test_index_policy_off_and_receipt_boundary(tmp_path):
    import pickle
    from types import SimpleNamespace
    from graphistry.compute.gfql.index.api import with_index_policy

    read, nodes, edges, _ = _write(tmp_path)
    index = _prepare(read)
    with pytest.raises(TypeError):
        pickle.dumps(index)
    with pytest.raises(ValueError):
        _bind_parquet(graphistry.bind(), read, csr=SimpleNamespace(read=read))
    graph = with_index_policy(_bind_parquet(graphistry.bind(), read, csr=index), "off")
    with index_trace() as trace:
        actual = _hop(graph, nodes[1:2].select("id"))
    assert_frame_equal(actual._edges, edges[:4])
    assert all(s.get("seam") != "prepared_parquet_csr" for s in trace)


def test_page_indexed_node_properties_use_native_lookup(tmp_path):
    read, nodes, edges, _ = _write(tmp_path)
    for file, part in zip(read.node_files, (nodes[:2], nodes[2:])):
        pq.write_table(part.to_arrow(), file, write_page_index=True)
    graph = _bind_parquet(graphistry.bind(), read, csr=_prepare(read))
    assert_frame_equal(_hop(graph, nodes[1:2].select("id"))._edges, edges[:4])


@pytest.mark.route_engaged("prepared-parquet-csr")
@pytest.mark.parametrize("properties,expected", [(False, ["nodes"]), (True, ["edges", "nodes"])])
def test_csr_rehydrates_only_uncovered_tables(tmp_path, monkeypatch, properties, expected):
    from graphistry.compute.gfql.lazy.engine.polars import hop_parquet

    read, nodes, _, _ = _write(tmp_path, properties=properties)
    graph = _bind_parquet(graphistry.bind(), read, csr=_prepare(read))
    original = hop_parquet._rehydrate
    calls = []
    def observe(frame, *args):
        calls.append("edges" if frame is graph._edges else "nodes")
        return original(frame, *args)
    monkeypatch.setattr(hop_parquet, "_rehydrate", observe)
    assert _hop(graph, nodes[1:2].select("id"))._edges.height == 4
    assert calls == expected


@pytest.mark.route_engaged("prepared-parquet-csr")
@pytest.mark.parametrize("interruption", ["none", "cancel", "timeout", "limit"])
def test_release_maps_after_hop(tmp_path, monkeypatch, interruption):
    from graphistry.compute.gfql.lazy.engine.polars import hop_parquet, prepared_csr

    read, nodes, _, _ = _write(tmp_path)
    index = _prepare(read)
    graph = _bind_parquet(graphistry.bind(), read, csr=index)
    mapped = []
    new_map = prepared_csr.mmap.mmap
    cancel = Event()
    clock = [100.]
    def observe(*args, **kwargs):
        resource = new_map(*args, **kwargs)
        mapped.append(resource)
        if interruption == "cancel":
            cancel.set()
        elif interruption == "timeout":
            clock[0] += 60.
        return resource
    monkeypatch.setattr(prepared_csr.mmap, "mmap", observe)
    monkeypatch.setattr(hop_parquet, "monotonic", lambda: clock[0])
    opts = dict(cancel_event=cancel, max_edges=2 if interruption == "limit" else 4)
    if interruption == "none":
        assert _hop(graph, nodes[1:2].select("id"), **opts)._edges.height == 4
    else:
        with pytest.raises(CancelledError if interruption == "cancel" else HopLimitError):
            _hop(graph, nodes[1:2].select("id"), **opts)
    assert mapped and all(resource.closed for resource in mapped)


def test_properties_follow_native_parquet_interpretation(tmp_path):
    import datetime
    import pyarrow as pa

    read, nodes, edges, _ = _write(tmp_path)
    for file, part in zip(read.edge_files, (edges[:2], edges[2:])):
        dates = pa.array([datetime.date(2023, 1, 1)] * part.height, type=pa.date64())
        pq.write_table(part.to_arrow().append_column("date", dates), file)
    native = _bind_parquet(graphistry.bind(), read)
    graph = _bind_parquet(graphistry.bind(), read, csr=_prepare(read))
    seeds = nodes[1:2].select("id")
    assert_frame_equal(_hop(graph, seeds)._edges, _hop(native, seeds)._edges)


@pytest.mark.parametrize("role", ["node", "edge"])
@pytest.mark.parametrize("kind", ["struct", "tensor"])
def test_nested_single_leaf_is_outside_flat_format(tmp_path, role, kind):
    import pyarrow as pa

    read, nodes, edges, _ = _write(tmp_path)
    files, frame = (read.node_files, nodes) if role == "node" else (read.edge_files, edges)
    for file, part in zip(files, (frame[:2], frame[2:])):
        if kind == "tensor":
            tensor = pa.fixed_shape_tensor(pa.int64(), [2])
            storage = pa.array([[5, 6]] * part.height, type=tensor.storage_type)
            table = part.to_arrow().append_column("element", pa.ExtensionArray.from_storage(tensor, storage))
        else:
            table = part.with_columns(pl.struct(pl.lit(1).alias("p")).alias("p")).to_arrow()
        pq.write_table(table, file)
    with pytest.raises(ValueError, match="flat"):
        _prepare(read)


@pytest.mark.parametrize("role", ["node", "edge"])
def test_legacy_repeated_primitive_declines_preparation(tmp_path, role):
    # The Parquet schema declares "repeated int64 p" directly, without a LIST group.
    fixture = Path(__file__).with_name("fixtures") / "repeated-primitive.parquet"
    read, _, _, _ = _write(tmp_path)
    paths = read.node_files if role == "node" else read.edge_files
    paths[-1].write_bytes(fixture.read_bytes())
    with pytest.raises(ValueError, match="flat"):
        _prepare(read)


@pytest.mark.parametrize("dtype", [pl.Int32, pl.UInt32, pl.Int64, pl.UInt64])
def test_empty_csr_and_edge_identity_width(tmp_path, dtype):
    read, nodes, edges, _ = _write(tmp_path)
    low = -(1 << 31) if dtype in (pl.Int32, pl.Int64) else 0
    edges = edges.with_columns(pl.Series("id", range(low, low + edges.height), dtype=dtype))
    for file, part in zip(read.edge_files, (edges[:2], edges[2:])):
        pq.write_table(part.to_arrow(), file)
    index = _prepare(read)
    graph = _bind_parquet(graphistry.bind(), read, csr=index)
    assert_frame_equal(_hop(graph, nodes[1:2].select("id"))._edges, edges[:4])
    for file in read.edge_files:
        pq.write_table(edges.clear().to_arrow(), file)
    for file in read.node_files:
        pq.write_table(nodes.clear().to_arrow(), file)
    directory = tmp_path / "empty-index"
    index = _PreparedCSR(read, directory, _prepare_csr(read, directory))
    empty = _hop(_bind_parquet(graphistry.bind(), read, csr=index), nodes.select("id"))
    assert_frame_equal(empty._nodes, nodes.clear())
    assert_frame_equal(empty._edges, edges.clear())


def test_large_unsorted_source_declines_before_publication(tmp_path, monkeypatch):
    from graphistry.compute.gfql.lazy.engine.polars import prepared_csr

    read, _, edges, _ = _write(tmp_path)
    edges = edges.with_columns(pl.int_range(pl.len(), dtype=pl.UInt64).alias("id"))
    for file, part in zip(read.edge_files, (edges[:1], edges[1:])):
        pq.write_table(part.to_arrow(), file)
    monkeypatch.setattr(prepared_csr, "_UNORDERED_ID_BYTES", 0)
    with pytest.raises(ValueError, match="ordered by source"):
        _prepare(read)
    assert not (tmp_path / "index").exists()


@pytest.mark.parametrize("dtype,low", [
    (pl.Int32, -(2**31)), (pl.Int64, -(2**63)), (pl.UInt32, 2**32 - 12), (pl.UInt64, 2**64 - 12),
])
def test_destination_membership_preserves_index_and_hop(tmp_path, monkeypatch, dtype, low):
    from graphistry.compute.gfql.lazy.engine.polars import prepared_csr

    read, nodes, edges, old = _write(tmp_path, dtype)
    def remap(frame, keys):
        return frame.with_columns([pl.Series(k, [low + 2 * (v - old) for v in frame[k]], dtype=dtype) for k in keys])
    nodes, edges = remap(nodes, ("id",)), remap(edges, ("from", "to"))
    for files, frame in ((read.node_files, nodes), (read.edge_files, edges)):
        for file, part in zip(files, (frame[:2], frame[2:])):
            pq.write_table(part.to_arrow(), file)
    vertices = nodes["id"].sort().to_numpy()
    table = prepared_csr._destination_table(vertices, len(edges), 4096)
    assert table is not None and table.tolist() == [True, False] * 4 + [True]
    assert prepared_csr._destination_table(vertices, len(edges), 1) is None
    dense, sorted_ids = tmp_path / "dense", tmp_path / "sorted"
    routes = set()
    validate = prepared_csr._valid_destinations
    def observe(vertices, dst, present):
        routes.add(present is not None)
        return validate(vertices, dst, present)
    monkeypatch.setattr(prepared_csr, "_valid_destinations", observe)
    digest = _prepare_csr(read, dense, destination_workspace_bytes=4096)
    assert routes == {True}
    routes.clear()
    assert _prepare_csr(read, sorted_ids) == digest
    assert routes == {False}
    graph = _bind_parquet(graphistry.bind(), read, csr=_PreparedCSR(read, dense, digest))
    result = _hop(graph, nodes[1:2].select("id"))
    assert_frame_equal(result._nodes, nodes[[0, 1, 3]])
    assert_frame_equal(result._edges, edges[:4])
    missing = [low + 1, low + 9]
    if dtype in (pl.UInt32, pl.UInt64):
        missing.append(low - 1)
    for value in missing:
        invalid = edges[2:].with_columns(pl.Series("to", [*edges["to"][2:-1].to_list(), value], dtype=dtype))
        pq.write_table(invalid.to_arrow(), read.edge_files[1])
        for budget in (4096, 0):
            with pytest.raises(ValueError, match="endpoint closure"):
                _prepare_csr(read, tmp_path / "invalid", destination_workspace_bytes=budget)
        assert not (tmp_path / "invalid").exists()


def test_sparse_destination_domain_and_allocation_decline(monkeypatch):
    import numpy as np
    from graphistry.compute.gfql.lazy.engine.polars import prepared_csr

    vertices = np.array([0, 2**64 - 1], dtype=np.uint64)
    assert prepared_csr._destination_table(vertices, 100, 96 << 20) is None
    assert prepared_csr._valid_destinations(vertices, vertices[::-1], None)
    assert not prepared_csr._valid_destinations(vertices, np.array([1], dtype=np.uint64), None)
    def out_of_memory(*args, **kwargs):
        raise MemoryError()
    monkeypatch.setattr(np, "zeros", out_of_memory)
    assert prepared_csr._destination_table(vertices[:1], 10, 4096) is None


def test_sparse_uint64_domain_uses_sorted_lookup(tmp_path, monkeypatch):
    from graphistry.compute.gfql.lazy.engine.polars import prepared_csr

    read, _, _, _ = _write(tmp_path)
    high = 2**64 - 1
    nodes = pl.DataFrame({"id": pl.Series([high, 0, 1], dtype=pl.UInt64)})
    edges = pl.DataFrame({"from": nodes["id"][:2], "to": nodes["id"][1:], "id": [30, 10]})
    for files, frame in ((read.node_files, nodes), (read.edge_files, edges)):
        for path, part in zip(files, (frame[:1], frame[1:])):
            pq.write_table(part.to_arrow(), path)
    validate = prepared_csr._valid_destinations
    def sorted_only(vertices, dst, present):
        assert present is None
        return validate(vertices, dst, present)
    monkeypatch.setattr(prepared_csr, "_valid_destinations", sorted_only)
    directory = tmp_path / "index"
    digest = _prepare_csr(read, directory, destination_workspace_bytes=96 << 20)
    graph = _bind_parquet(graphistry.bind(), read, csr=_PreparedCSR(read, directory, digest))
    result = _hop(graph, nodes[:1])
    assert_frame_equal(result._nodes, nodes)
    assert_frame_equal(result._edges, edges)


def test_destination_lookup_releases_table_before_sorted_retry(tmp_path, monkeypatch):
    import weakref
    from graphistry.compute.gfql.lazy.engine.polars import prepared_csr

    read, _, _, _ = _write(tmp_path)
    expected = _prepare_csr(read, tmp_path / "ordinary")
    check = prepared_csr._valid_destinations
    attempted = []
    def low_memory(vertices, dst, present):
        if present is not None:
            attempted.append(weakref.ref(present))
            raise MemoryError()
        assert attempted[0]() is None
        return check(vertices, dst, None)
    monkeypatch.setattr(prepared_csr, "_valid_destinations", low_memory)
    assert _prepare_csr(read, tmp_path / "retry", destination_workspace_bytes=4096) == expected
    assert len(attempted) == 1


def test_destination_table_declines_unrepresentable_signed_offset():
    import numpy as np
    from graphistry.compute.gfql.lazy.engine.polars import prepared_csr

    vertices = np.array([-128, *range(-15, 16), 17], dtype=np.int8)
    assert prepared_csr._destination_table(vertices, 10, 4096) is None


def test_destination_lookup_can_fall_back_between_batches(tmp_path, monkeypatch):
    from graphistry.compute.gfql.lazy.engine.polars import prepared_csr

    read, _, _, _ = _write(tmp_path)
    expected = _prepare_csr(read, tmp_path / "sorted")
    validate = prepared_csr._valid_destinations
    dense_calls = []

    def fail_second_lookup(vertices, destinations, table):
        dense_calls.append(table is not None)
        if len(dense_calls) == 2:
            raise MemoryError()
        return validate(vertices, destinations, table)

    monkeypatch.setattr(prepared_csr, "_valid_destinations", fail_second_lookup)
    actual = _prepare_csr(read, tmp_path / "fallback", destination_workspace_bytes=4096)
    assert dense_calls[:2] == [True, True]
    assert len(dense_calls) > 3 and not any(dense_calls[2:])
    assert actual == expected


def test_destination_table_lives_only_during_edge_batches(tmp_path, monkeypatch):
    import weakref
    from graphistry.compute.gfql.lazy.engine.polars import prepared_csr

    read, _, edges, _ = _write(tmp_path)
    references = []
    allocate = prepared_csr._destination_table
    def track(*args):
        table = allocate(*args)
        references.append(weakref.ref(table))
        return table
    verify = prepared_csr._verify_edge_files
    def observe(read, schema, batch_rows, consume):
        assert not references
        rows = 0
        def batch_visit(batch):
            nonlocal rows
            consume(batch)
            rows += batch.num_rows
            if rows == len(edges):
                assert references[0]() is None
        return verify(read, schema, batch_rows, batch_visit)
    monkeypatch.setattr(prepared_csr, "_destination_table", track)
    monkeypatch.setattr(prepared_csr, "_verify_edge_files", observe)
    _prepare_csr(read, tmp_path / "index", destination_workspace_bytes=4096)
    assert len(references) == 1


def test_prepared_source_skips_scalar_return(tmp_path, monkeypatch):
    from graphistry.compute.gfql.lazy.engine.polars import hop_parquet

    read, nodes, edges, _ = _write(tmp_path)
    nodes = nodes.select("id")
    edges = edges.with_columns(pl.lit(7).alias("weight"))
    for files, frame in ((read.node_files, nodes), (read.edge_files, edges)):
        for file, part in zip(files, (frame[:2], frame[2:])):
            pq.write_table(part.to_arrow(), file, row_group_size=1)
    calls = []
    original = hop_parquet._use_scalar_edge_ids

    def inspect(*args):
        result = original(*args)
        calls.append(result)
        return result

    monkeypatch.setattr(hop_parquet, "_use_scalar_edge_ids", inspect)
    seeds = nodes[1:2]
    expected = _hop(_bind_parquet(graphistry.bind(), read), seeds)
    assert calls == [pl.__version__ == "2.1.0"]
    calls.clear()
    graph = _bind_parquet(graphistry.bind(), read, csr=_prepare(read))
    result = _hop(graph, seeds)
    assert_frame_equal(result._nodes, expected._nodes)
    assert_frame_equal(result._edges, expected._edges)
    assert not calls
