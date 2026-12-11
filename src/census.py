"""Whole-topology reductions, with matching raw and group-compressed host/device inputs."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
CLOCK = time.perf_counter


def memory():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return {"max_rss_kib": r.ru_maxrss, "major_faults": r.ru_majflt,
            "minor_faults": r.ru_minflt, "block_inputs": r.ru_inblock}


def build_cpu(target):
    if target.exists() and target.stat().st_mtime_ns >= (HERE / "census.cpp").stat().st_mtime_ns:
        return
    target.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        obj = Path(tmp) / "census.so"
        subprocess.run(["c++", "-O3", "-march=native", "-fopenmp", "-fPIC", "-std=c++17",
                        "-shared", str(HERE / "census.cpp"), "-o", str(obj)], check=True)
        os.replace(obj, target)


def inputs(layout, packed):
    meta = json.loads((layout / "complete").read_text())
    n = meta["nodes"]
    edge = np.memmap(layout / "edge.u64", mode="r", dtype="<u8")
    if edge.size != n + 1 or edge[0] != 0 or edge[-1] != meta["arcs"]:
        raise ValueError("edge directory disagrees with conversion receipt")
    if packed:
        data = np.memmap(layout / "pack.bin", mode="r", dtype="u1")
        offsets = np.memmap(layout / "byte.u64", mode="r", dtype="<u8")
        if offsets.size != n + 1 or offsets[0] != 0 or offsets[-1] != data.size:
            raise ValueError("byte directory disagrees with packed file")
    else:
        data = np.memmap(layout / "dest.u32", mode="r", dtype="<u4")
        offsets = edge
        if data.size != edge[-1]:
            raise ValueError("raw destination length disagrees with edge directory")
    return meta, edge, offsets, data


def cpu_run(args, edge, offsets, data):
    obj = args.build / "census.so"
    build_cpu(obj)
    lib = ctypes.CDLL(str(obj.resolve()))
    packed = args.layout == "packed"
    name = "census_raw"
    if packed:
        name = "census_packed_simd" if hasattr(lib, "census_packed_simd") and not args.scalar else "census_packed"
    fn = getattr(lib, name)
    ptrs = [data.ctypes.data, edge.ctypes.data]
    if packed:
        ptrs.append(offsets.ctypes.data)
    fn.argtypes = ([ctypes.c_void_p] * len(ptrs)
                   + [ctypes.c_uint64, ctypes.c_int, ctypes.c_void_p])
    fn.restype = None
    result = np.zeros(3, dtype="<u8")

    def execute():
        fn(*ptrs, len(edge) - 1, args.workers, result.ctypes.data)
        return [int(i) for i in result], {}
    return execute, {"workers": args.workers, "method": name, "compiler": subprocess.check_output(
        ["c++", "--version"], text=True).splitlines()[0], "flags": "-O3 -march=native -fopenmp"}


def shard_ranges(edge, offsets, data, packed, cap):
    start = 0
    nodes = len(edge) - 1
    # Directory bytes alone bound the largest possible range, even for empty source lists.
    offset_bytes = 16 if packed else 8
    while start < nodes:
        hi = min(nodes, start + cap // offset_bytes)
        def used(end):
            return int(offsets[end] - offsets[start]) * data.itemsize + (end - start + 1) * offset_bytes
        if used(hi) > cap:
            lo = start
            while hi > lo + 1:
                mid = (lo + hi) // 2
                if used(mid) <= cap:
                    lo = mid
                else:
                    hi = mid
            hi = lo
        if hi <= start:
            raise ValueError("device shard cap smaller than one source and its directory")
        yield start, hi
        start = hi


def gpu_run(args, edge, offsets, data):
    import cupy as cp
    started = CLOCK()
    kernel = cp.RawKernel((HERE / "census.cu").read_text(), "census", options=("--std=c++14",))
    kernel.compile()
    cp.cuda.Device().synchronize()
    packed = args.layout == "packed"
    nodes = len(edge) - 1
    if nodes >= 2**32 - 32768:
        raise ValueError("census GPU source index range exceeded")
    blocks = 256
    warps = blocks * 8
    partial = cp.empty((warps, 3), dtype=cp.uint64)
    stream = cp.cuda.get_current_stream()
    shard_cap = args.shard_mib * 2**20
    if args.self_test:
        shard_cap = min(shard_cap, 768)
    ranges = [(0, nodes)] if args.backend == "resident" else list(
        shard_ranges(edge, offsets, data, packed, shard_cap))
    initialized = CLOCK()
    def shard_size(start, stop):
        index_bytes = (stop - start + 1) * 8 * (2 if packed else 1)
        return index_bytes + int(offsets[stop] - offsets[start]) * data.itemsize

    def copy_at(slab, pos, arr):
        # Limit each blocking pageable request. CUDA controls any internal driver staging.
        step = 8 << 20
        for b in range(0, arr.nbytes, step):
            cp.cuda.runtime.memcpy(slab.data.ptr + pos + b, arr.ctypes.data + b,
                                   min(step, arr.nbytes - b), cp.cuda.runtime.memcpyHostToDevice)
        return slab[pos:pos + arr.nbytes]

    def upload(slab, start, stop):
        index = edge[start:stop + 1]
        gpu_edge = copy_at(slab, 0, index)
        pos = index.nbytes
        if packed:
            gpu_offsets = copy_at(slab, pos, offsets[start:stop + 1])
            pos += index.nbytes
        else:
            gpu_offsets = gpu_edge
        first, end = int(offsets[start]), int(offsets[stop])
        gpu_data = copy_at(slab, pos, data[first:end])
        return gpu_edge, gpu_offsets, gpu_data

    input_bytes = shard_size(0, nodes)
    capacity = max(shard_size(*s) for s in ranges)
    free, _ = cp.cuda.runtime.memGetInfo()
    if capacity + (128 << 20) > free:
        raise MemoryError(f"input slab needs {capacity} bytes plus workspace; free={free}")
    slab = cp.empty(capacity, dtype=cp.uint8)
    resident = upload(slab, 0, nodes) if args.backend == "resident" else None
    stream.synchronize()
    prep_seconds = CLOCK() - initialized
    props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    info = {"cupy": cp.__version__, "device": props["name"].decode(),
            "initialize_compile_s": initialized - started, "slab_setup_s": prep_seconds,
            "resident_upload_bytes": input_bytes if resident else 0, "input_bytes": input_bytes,
            "reusable_input_slab_bytes": capacity, "pageable_copy_request_cap_mib": 8,
            "shards": len(ranges), "shard_input_cap_bytes": shard_cap,
            "resident_after_upload": bool(resident), "partial_bytes": partial.nbytes}

    def execute():
        counts = np.zeros(3, np.uint64)
        uploaded = 0
        for start, stop in ranges:
            if resident is None:
                gpu_edge, gpu_offsets, gpu_data = upload(slab, start, stop)
                uploaded += shard_size(start, stop)
            else:
                gpu_edge, gpu_offsets, gpu_data = resident
            kernel((blocks,), (256,), (gpu_data, gpu_edge, gpu_offsets, np.uint32(start),
                   np.uint32(stop - start), np.uint64(edge[start]), np.uint64(offsets[start]),
                   np.int32(packed), partial))
            counts += cp.asnumpy(partial.sum(axis=0, dtype=cp.uint64))
        stream.synchronize()
        return [int(x) for x in counts], {"streamed_upload_bytes": uploaded}
    return execute, info


def fixture(directory):
    n = 97
    edges, byte, raw, pack = [0], [0], [], bytearray()
    for src in range(n):
        size = (0, 1, 3, 31, 32, 33, 65)[src % 7]
        # Codec stress fixture uses a larger destination namespace to exercise all four widths.
        dests = [src + sum((1, 256, 65536, 16777216)[i % 4] for i in range(k))
                 for k in range(size)]
        for j in range(0, len(dests), 32):
            values = dests[j:j + 32]
            widths, body = bytearray((len(values) + 3) // 4), bytearray()
            previous = 0
            for lane, value in enumerate(values):
                gap = value - previous
                previous = value
                width = max(1, (gap.bit_length() + 7) // 8)
                widths[lane // 4] |= (width - 1) << (2 * (lane % 4))
                body += gap.to_bytes(width, "little")
            pack += widths + body
        raw.extend(dests)
        byte.append(len(pack))
        edges.append(len(raw))
    for name, values, dtype in [("edge.u64", edges, "<u8"), ("byte.u64", byte, "<u8"),
                                ("dest.u32", raw, "<u4")]:
        np.array(values, dtype).tofile(directory / name)
    (directory / "pack.bin").write_bytes(pack)
    meta = {"nodes": n, "arcs": len(raw), "loops": sum(edges[i] != edges[i + 1] for i in range(n))}
    (directory / "complete").write_text(json.dumps(meta))
    return sum(raw)


def publisher(path):
    if path is None:
        return None
    with path.open() as source:
        return {k.strip(): int(v) for k, v in (line.split("=", 1) for line in source if "=" in line)
                if k.strip() in ("arcs", "loops", "nodes")}


def run(args):
    meta, edge, offsets, data = inputs(args.directory, args.layout == "packed")
    original = publisher(args.publisher_stats)
    if original is not None and (len(original) != 3 or any(meta[k] != v for k, v in original.items())):
        raise ValueError("publisher census does not match conversion metadata")
    before = memory()
    setup = CLOCK()
    execute, specifics = (cpu_run if args.backend == "cpu" else gpu_run)(args, edge, offsets, data)
    info = {"backend": args.backend, "layout": args.layout, "numpy": np.__version__, "setup_s": CLOCK() - setup,
            "source_sha256": {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest()
                              for f in ("census.cpp", "census.cu", "census.py")},
            "publisher": original, "fixture": args.self_test, "nodes": meta["nodes"],
            "before": before, "cpu_affinity": sorted(os.sched_getaffinity(0)), **specifics}
    for i in range(args.repeats):
        start = CLOCK()
        counts, extra = execute()
        seconds = CLOCK() - start
        arcs, total, loops = counts
        passed = (arcs == meta["arcs"] and loops == meta["loops"] and
                  (args.expected_sum is None or args.expected_sum == total))
        receipt = {**info, **extra, "iteration": i, "elapsed_s": seconds, "after": memory(), "arcs": arcs,
                   "sum_dst": total, "self_loops": loops, "passed": passed, "expected_sum": args.expected_sum}
        print(json.dumps(receipt), flush=True)
        if not passed:
            raise ValueError("census mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("data/layout"))
    parser.add_argument("--build", type=Path, default=Path("build"))
    parser.add_argument("--backend", choices=("cpu", "stream", "resident"), required=True)
    parser.add_argument("--layout", choices=("raw", "packed"), required=True)
    parser.add_argument("--scalar", action="store_true", help="Use scalar compressed CPU decoder.")
    parser.add_argument("--workers", default=len(os.sched_getaffinity(0)), type=int)
    parser.add_argument("--shard-mib", default=128, type=int)
    parser.add_argument("--publisher-stats", type=Path)
    parser.add_argument("--expected-sum", type=int)
    parser.add_argument("--repeats", default=3, type=int)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if min(args.workers, args.shard_mib, args.repeats) < 1:
        parser.error("counts must be positive")
    if args.self_test:
        with tempfile.TemporaryDirectory() as tmp:
            args.directory = Path(tmp)
            args.expected_sum = fixture(args.directory)
            run(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
