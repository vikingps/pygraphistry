"""Explicit preparation and verified read-only access to one local forward CSR index."""

from __future__ import annotations

from contextlib import contextmanager, ExitStack, suppress
from dataclasses import dataclass
from hashlib import sha256
import json
import mmap
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterator, NoReturn, Optional, TYPE_CHECKING

import numpy as np
from packaging.version import Version

from graphistry.compute.gfql.hop_limits import HopLimitError, HopLimits
from .parquet_source import (
    _BATCH_ROWS, _file_stamps, _FileStamp, _ParquetRead, _regular_file_stat,
    _scan_files, _UNORDERED_ID_BYTES, _verify_edge_files,
)

if TYPE_CHECKING:
    import polars as pl
    from pyarrow import RecordBatch


_ARRAYS = ("vertices", "offsets", "neighbors", "edge_ids", "ordinals")
_DTYPES = {"Int32": "<i4", "UInt32": "<u4", "Int64": "<i8", "UInt64": "<u8"}


def _schemas(read: _ParquetRead) -> tuple[pl.Schema, pl.Schema]:
    import polars as pl
    import pyarrow.parquet as pq

    # Check physical nesting before Polars inspects unsupported Arrow extension types.
    for path in (*read.node_files, *read.edge_files):
        physical = pq.read_metadata(path).schema
        for i in range(len(physical)):
            leaf = physical.column(i)
            if leaf.max_repetition_level or leaf.path != leaf.name:
                raise ValueError("Prepared CSR requires flat node and edge schemas")
    nodes = _scan_files(read.node_files).collect_schema()
    edges = _scan_files(read.edge_files).collect_schema()
    if any(pl.col(key).meta.has_multiple_outputs() for key in read.bindings):
        raise ValueError("Prepared CSR requires literal column bindings")
    node = nodes.get(read.node)
    if (str(node) not in _DTYPES or node != edges.get(read.source) or node != edges.get(read.destination)
            or str(edges.get(read.edge)) not in _DTYPES):
        raise ValueError("Prepared CSR requires matching integer endpoints and an integer edge identity")
    return nodes, edges


def _vertices(read: _ParquetRead, schema: pl.Schema) -> np.ndarray:
    import pyarrow as pa
    import pyarrow.parquet as pq

    count = sum(pq.read_metadata(path).num_rows for path in read.node_files)
    vertices = np.empty(count, dtype=_DTYPES[str(schema[read.node])])
    offset = 0
    for path in read.node_files:
        if tuple(_scan_files((path,)).collect_schema().items()) != tuple(schema.items()):
            raise ValueError("Prepared CSR requires identical ordered node schemas")
        with pq.ParquetFile(path, memory_map=True) as parquet:
            if parquet.schema_arrow.field(read.node).type != pa.from_numpy_dtype(vertices.dtype):
                raise ValueError("Prepared CSR requires matching native and Arrow node identity types")
            for batch in parquet.iter_batches(columns=[read.node], batch_size=_BATCH_ROWS, use_threads=False):
                ids = batch.column(batch.schema.get_field_index(read.node))
                if ids.null_count:
                    raise ValueError("Prepared CSR requires non-null node identities")
                end = offset + len(ids)
                vertices[offset:end] = ids.to_numpy()
                offset = end
    if offset != count:
        raise ValueError("Prepared CSR node counts disagree")
    vertices.sort()
    if np.any(vertices[1:] == vertices[:-1]):
        raise ValueError("Prepared CSR requires unique node identities")
    return vertices


def _digest(
    root: Path, read: _ParquetRead, stamps: tuple[_FileStamp, ...], nodes: pl.Schema, edges: pl.Schema,
) -> str:
    identity = ("gfql-forward-csr-v1-le", list(map(str, read.node_files)), list(map(str, read.edge_files)),
                read.bindings, read.revision, stamps,
                [(k, str(v)) for k, v in nodes.items()], [(k, str(v)) for k, v in edges.items()])
    digest = sha256(json.dumps(identity, separators=(",", ":")).encode())
    for name in _ARRAYS:
        with (root / name).open("rb") as stream:
            digest.update(os.fstat(stream.fileno()).st_size.to_bytes(8, "little"))
            for chunk in iter(lambda: stream.read(4 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _destination_table(vertices: np.ndarray, rows: int, workspace_bytes: int) -> Optional[np.ndarray]:
    if workspace_bytes <= 0 or not len(vertices) or not rows:
        return None
    span = int(vertices[-1]) - int(vertices[0]) + 1
    batch = min(_BATCH_ROWS, max(len(vertices), rows))
    # Subtraction, native indices and the gathered validity mask can coexist.
    scratch = batch * (vertices.itemsize + np.dtype(np.intp).itemsize + 1)
    max_index = min(np.iinfo(vertices.dtype).max, np.iinfo(np.intp).max - 1)
    if span - 1 > max_index or span > 8 * len(vertices) or span + scratch > workspace_bytes:
        return None
    try:
        present = np.zeros(span, dtype=np.bool_)
        for start in range(0, len(vertices), _BATCH_ROWS):
            present[vertices[start:start + _BATCH_ROWS] - vertices[0]] = True
        return present
    except MemoryError:
        return None


def _valid_destinations(vertices: np.ndarray, dst: np.ndarray, present: Optional[np.ndarray]) -> bool:
    if present is not None:
        if int(dst.min()) < int(vertices[0]) or int(dst.max()) > int(vertices[-1]):
            return False
        return bool(np.all(present[dst - vertices[0]]))
    # Integer unique may hash before sorting the same keys for binary search.
    ordered = np.sort(dst)
    first = np.empty(ordered.size, dtype=np.bool_)
    first[:1] = True
    first[1:] = ordered[1:] != ordered[:-1]
    keys = ordered[first]
    at = np.searchsorted(vertices, keys)
    return not np.any(at == len(vertices)) and bool(np.all(vertices[at] == keys))


def _prepare_csr(read: _ParquetRead, directory: Path, *, destination_workspace_bytes: int = 0) -> str:
    """Build into a new directory. Keep the returned trusted digest separately for explicit opening."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    if Version(pa.__version__) < Version("14.0.1"):
        raise NotImplementedError("Prepared CSR requires PyArrow 14.0.1 or newer")
    if directory.exists():
        raise FileExistsError(directory)
    stamps = _file_stamps(read)
    nodes, edges = _schemas(read)
    vertices = _vertices(read, nodes)
    counts = np.zeros(len(vertices) + 1, dtype="<i8")
    rows = sum(pq.read_metadata(path).num_rows for path in read.edge_files)
    present: Optional[np.ndarray] = None
    sources = np.empty(rows, dtype=vertices.dtype) if rows * vertices.itemsize <= _UNORDERED_ID_BYTES else None
    edge_dtype = _DTYPES[str(edges[read.edge])]
    cursor = 0
    previous = None
    sorted_source = True
    with TemporaryDirectory(dir=directory.parent) as tmp:
        root = Path(tmp) / "index"
        root.mkdir()
        vertices.tofile(root / "vertices")
        with (root / "neighbors").open("wb") as neighbors, (root / "edge_ids").open("wb") as identities:
            def consume(batch: RecordBatch) -> None:
                nonlocal cursor, previous, sorted_source, present
                source = batch.column(batch.schema.get_field_index(read.source))
                destination = batch.column(batch.schema.get_field_index(read.destination))
                if source.null_count or destination.null_count:
                    raise ValueError("Prepared CSR requires non-null endpoints")
                src, dst = source.to_numpy(), destination.to_numpy()
                keys, freq = np.unique(src, return_counts=True)
                at = np.searchsorted(vertices, keys)
                if np.any(at == len(vertices)) or np.any(vertices[at] != keys):
                    raise ValueError("Prepared CSR requires endpoint closure")
                if cursor == 0:
                    present = _destination_table(vertices, rows, destination_workspace_bytes)
                valid: Optional[bool] = None
                if present is not None:
                    try:
                        valid = _valid_destinations(vertices, dst, present)
                    except MemoryError:
                        present = None
                if valid is None:
                    valid = _valid_destinations(vertices, dst, None)
                if not valid:
                    raise ValueError("Prepared CSR requires endpoint closure")
                counts[at + 1] += freq
                if sorted_source and ((previous is not None and int(src[0]) < previous) or np.any(src[1:] < src[:-1])):
                    sorted_source = False
                    if sources is None:
                        raise ValueError("Large prepared CSR sources must be ordered by source")
                if sources is not None:
                    sources[cursor:cursor + len(src)] = src
                previous = int(src[-1])
                cursor += len(src)
                if cursor == rows:
                    present = None
                dst.astype(vertices.dtype, copy=False).tofile(neighbors)
                batch.column(batch.schema.get_field_index(read.edge)).to_numpy().astype(edge_dtype, copy=False).tofile(identities)

            _verify_edge_files(read, edges, _BATCH_ROWS, consume)
        counts.cumsum(out=counts)
        if int(counts[-1]) != rows or cursor != rows:
            raise ValueError("Prepared CSR offsets disagree with source cardinality")
        counts.tofile(root / "offsets")
        with (root / "ordinals").open("wb") as ordinals:
            if not sorted_source and sources is not None:
                np.argsort(sources, kind="stable").astype("<i8", copy=False).tofile(ordinals)
        digest = _digest(root, read, stamps, nodes, edges)
        if _file_stamps(read) != stamps:
            raise ValueError("Parquet source changed during CSR preparation")
        root.rename(directory)
    return digest


def _close_mapping(mapping: mmap.mmap) -> None:
    # A borrowed NumPy view owns its mapping until the last buffer export is released.
    with suppress(BufferError):
        mapping.close()


@dataclass
class _MappedCSR:
    vertices: np.ndarray
    offsets: np.ndarray
    neighbors: np.ndarray
    edge_ids: np.ndarray
    ordinals: np.ndarray

    def release(self) -> None:
        self.vertices = self.offsets = self.neighbors = self.edge_ids = self.ordinals = np.empty(0, dtype=np.int64)

    def gather(
        self, frontier: pl.Series, keys: tuple[str, str, str], ordinal: str, limits: HopLimits, remaining_bytes: int,
    ) -> Optional[pl.DataFrame]:
        import polars as pl

        if len(frontier) * 64 > remaining_bytes:
            return None
        ids = frontier.to_numpy()
        at = np.searchsorted(self.vertices, ids)
        if np.any(at == len(self.vertices)) or np.any(self.vertices[at] != ids):
            raise ValueError("Prepared CSR frontier is outside its certified node set")
        starts = self.offsets[at]
        counts = self.offsets[at + 1] - starts
        total = int(counts.sum())
        if total > limits.max_edges:
            raise HopLimitError("Parquet hop exceeded max_edges in frontier scan")
        if total * 96 + len(ids) * 64 > remaining_bytes:
            return None
        flat = np.arange(total, dtype=np.int64) + np.repeat(starts - (counts.cumsum() - counts), counts)
        physical = self.ordinals[flat] if self.ordinals.size else flat
        return pl.DataFrame({keys[0]: np.repeat(self.vertices[at], counts),
                             keys[1]: self.neighbors[physical], keys[2]: self.edge_ids[physical],
                             ordinal: physical})


@dataclass(frozen=True, init=False)
class _PreparedCSR:
    """Verified receipt. The caller keeps the source and sidecar stable through every use."""

    read: _ParquetRead
    directory: Path
    source_stamps: tuple[_FileStamp, ...]
    artifact_stamps: tuple[_FileStamp, ...]
    dtypes: tuple[str, ...]

    def __init__(self, read: _ParquetRead, directory: Path, trusted_digest: str) -> None:
        directory = directory.absolute()
        source = _file_stamps(read)
        artifacts = self._stamps(directory)
        nodes, edges = _schemas(read)
        if _digest(directory, read, source, nodes, edges) != trusted_digest:
            raise ValueError("Prepared CSR digest does not match its ordered source or artifact")
        node_dtype = _DTYPES[str(nodes[read.node])]
        dtypes = (node_dtype, "<i8", node_dtype, _DTYPES[str(edges[read.edge])], "<i8")
        object.__setattr__(self, "read", read)
        object.__setattr__(self, "directory", directory)
        object.__setattr__(self, "dtypes", dtypes)
        object.__setattr__(self, "source_stamps", source)
        object.__setattr__(self, "artifact_stamps", artifacts)
        with self.mapped() as arrays:
            if (len(arrays.offsets) != len(arrays.vertices) + 1 or arrays.offsets[0] != 0
                    or arrays.offsets[-1] != len(arrays.edge_ids) or len(arrays.neighbors) != len(arrays.edge_ids)
                    or arrays.ordinals.size not in (0, len(arrays.edge_ids))):
                raise ValueError("Invalid prepared CSR offsets or cardinality")

            for i in range(0, len(arrays.vertices), _BATCH_ROWS):
                stop = min(i + _BATCH_ROWS, len(arrays.vertices))
                if np.any(arrays.offsets[i + 1:stop + 1] < arrays.offsets[i:stop]):
                    raise ValueError("Invalid prepared CSR offset order")
        self.check_source()

    def __getstate__(self) -> NoReturn:
        raise TypeError("Open prepared CSR artifacts explicitly using their trusted digest")

    @staticmethod
    def _stamps(directory: Path) -> tuple[_FileStamp, ...]:
        return tuple((s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
                     for s in (_regular_file_stat(directory / name) for name in _ARRAYS))

    def check_source(self) -> None:
        if _file_stamps(self.read) != self.source_stamps or self._stamps(self.directory) != self.artifact_stamps:
            raise ValueError("Prepared CSR source or artifact changed")

    @contextmanager
    def mapped(self) -> Iterator[_MappedCSR]:
        with ExitStack() as stack:
            arrays: list[np.ndarray] = []
            try:
                for name, dtype, stamp in zip(_ARRAYS, self.dtypes, self.artifact_stamps):
                    file = stack.enter_context((self.directory / name).open("rb"))
                    st = os.fstat(file.fileno())
                    if (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns) != stamp:
                        raise ValueError("Prepared CSR artifact changed")
                    size = np.dtype(dtype).itemsize
                    if st.st_size % size:
                        raise ValueError("Invalid prepared CSR array width")
                    if st.st_size:
                        mapped = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
                        stack.callback(_close_mapping, mapped)
                        arrays.append(np.frombuffer(mapped, dtype=dtype))
                    else:
                        arrays.append(np.empty(0, dtype=dtype))
                result = _MappedCSR(*arrays)
                stack.callback(result.release)
                yield result
            finally:
                arrays.clear()
