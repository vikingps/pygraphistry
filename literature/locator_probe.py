"""Compare relationship retrieval I/O with identical, complete typed output rows."""
import argparse
from bisect import bisect_left
import hashlib
import json
from pathlib import Path
import random
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq


ROWS = 32768
GROUP = 1024
FIRST_ID = 2**63 + 11


class CountingReader:
    def __init__(self, path):
        self.file = path.open("rb")
        self.bytes = 0
        self.requests = 0

    def read(self, size=-1):
        data = self.file.read(size)
        self.bytes += len(data)
        self.requests += 1
        return data

    def __getattr__(self, name):
        return getattr(self.file, name)


def schema(wide):
    fields = [("id", pa.uint64()), ("src", pa.int32()), ("dst", pa.int32()),
              ("type", pa.string()), ("rank", pa.int16())]
    if wide:
        fields.append(("body", pa.binary()))
    return pa.schema(fields)


def record(key, wide):
    # Shared endpoints and types deliberately do not identify an individual edge.
    row = {"id": FIRST_ID + key, "src": key % 8, "dst": key % 16,
           "type": ["mention", "reply", "edit"][key % 3],
           "rank": None if key % 5 == 0 else key % 41}
    if wide:
        row["body"] = None if key % 7 == 0 else hashlib.shake_256(key.to_bytes(4, "little")).digest(192)
    return row


def make_file(path, order, wide):
    with pq.ParquetWriter(path, schema(wide), compression="zstd", use_dictionary=False) as writer:
        for offset in range(0, len(order), GROUP):
            rows = [record(k, wide) for k in order[offset:offset + GROUP]]
            writer.write_table(pa.Table.from_pylist(rows, schema(wide)), row_group_size=GROUP)


def physical_groups(keys, position):
    groups = {}
    for key in keys:
        group, row = divmod(position[key], GROUP)
        groups.setdefault(group, []).append(row)
    return groups


def retrieve(path, strategy, keys, position, wide):
    selected = {FIRST_ID + key for key in keys}
    ids = sorted(selected)
    io = CountingReader(path)
    try:
        reader = pq.ParquetFile(io, pre_buffer=False)
        assert reader.schema_arrow.equals(schema(wide))
        footer_bytes = io.bytes
        groups = reader.metadata.num_row_groups
        located = physical_groups(keys, position) if strategy == "known_locator" else {}
        inspected = []
        output = []
        if strategy != "known_locator":
            for group in range(groups):
                stats = reader.metadata.row_group(group).column(0).statistics
                if stats is not None and stats.has_min_max:
                    first = bisect_left(ids, stats.min)
                    if first == len(ids) or ids[first] > stats.max:
                        continue
                inspected.append(group)
                if strategy == "eager_range":
                    full = reader.read_row_group(group, use_threads=False).to_pylist()
                    output.extend(row for row in full if row["id"] in selected)
                else:
                    values = reader.read_row_group(group, columns=["id"], use_threads=False).column(0)
                    hits = [i for i, v in enumerate(values.to_pylist()) if v in selected]
                    if hits:
                        located[group] = hits
        payload_groups = inspected if strategy == "eager_range" else sorted(located)
        for group in sorted(located):
            full = reader.read_row_group(group, use_threads=False)
            output.extend(full.take(pa.array(located[group], pa.int32())).to_pylist())
        answer = pa.Table.from_pylist(sorted(output, key=lambda row: row["id"]), schema(wide))
        expected = pa.Table.from_pylist([record(k, wide) for k in sorted(keys)], schema(wide))
        assert answer.equals(expected) and len(answer) == len(keys)
        sink = pa.BufferOutputStream()
        with pa.ipc.new_stream(sink, answer.schema) as writer:
            writer.write_table(answer)
        return {"strategy": strategy, "footer_bytes": footer_bytes,
                "total_requested_bytes": io.bytes, "read_calls": io.requests,
                "inspected_id_groups": len(inspected), "payload_groups": len(payload_groups),
                "rows": len(answer), "answer_sha256": hashlib.sha256(sink.getvalue()).hexdigest(),
                "full_relationship_rows_equal": True}
    finally:
        io.file.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    receipts = []
    for layout in ["ordered", "permuted"]:
        order = list(range(ROWS))
        if layout == "permuted":
            random.Random(42).shuffle(order)
        position = {key: index for index, key in enumerate(order)}
        workloads = {"contiguous_ids": list(range(12000, 12008)),
                     "one_per_group": [order[i * GROUP + 512] for i in range(ROWS // GROUP)]}
        for wide in [False, True]:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "properties.parquet"
                make_file(path, order, wide)
                for workload, keys in workloads.items():
                    for strategy in ["eager_range", "id_then_gather", "known_locator"]:
                        receipt = retrieve(path, strategy, keys, position, wide)
                        receipt.update(layout=layout, schema="wide" if wide else "narrow",
                                       workload=workload, parquet_bytes=path.stat().st_size)
                        receipts.append(receipt)
    args.output.write_text(json.dumps({"pyarrow": pa.__version__, "rows": ROWS,
                                      "row_group_rows": GROUP, "receipts": receipts}, indent=2) + "\n")


if __name__ == "__main__":
    main()
