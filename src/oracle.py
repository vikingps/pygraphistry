"""Calculate complete crawl answers using the original BVGraph and original binary URL rows."""

import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NODES = 105_896_555
ARCS = 3_738_733_648
SIZES = {"graph": 751_705_569, "urls.gz": 1_049_456_097, "properties": 1_259}


def digest_file(path, algorithm="sha256"):
    with path.open("rb") as file:
        return hashlib.file_digest(file, algorithm).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def verify_source(base, fields):
    publisher = {}
    for line in base.with_suffix(".md5sums").read_text().splitlines():
        digest, name = line.split()
        publisher[name] = digest
    verified = {}
    for ext in fields:
        path = base.with_suffix("." + ext)
        if path.stat().st_size != SIZES[ext] or digest_file(path, "md5") != publisher[path.name]:
            raise ValueError(f"Publisher size or checksum differs for {path.name}")
        verified[ext] = publisher[path.name]
    return verified


def read_lists(path, wanted, nodes, arcs, census):
    output = {}
    with path.open("rb") as stream:
        header = struct.unpack(">IIQI", stream.read(20))
        if header != (0x57474231, nodes, arcs, len(wanted)):
            raise ValueError("Invalid selection header")
        for source in wanted:
            key, degree, ordinal = struct.unpack(">IIQ", stream.read(16))
            if key != source or ordinal + degree > arcs:
                raise ValueError("Source record out of range")
            data = stream.read(4 * degree)
            if len(data) != 4 * degree:
                raise ValueError("Incomplete source record")
            output[key] = ordinal, np.frombuffer(data, dtype=">i4")
        if census:
            count, sum_dst, loops = struct.unpack(">QQQ", stream.read(24))
            if count != arcs:
                raise ValueError("Census arc count differs")
            census = {"arcs": count, "sum_dst": sum_dst, "loops": loops}
        if stream.read(1):
            raise ValueError("Unexpected trailing data")
    return output, census


def extract(java, base, folder, selected, nodes, arcs, stage):
    wanted = sorted(set(selected))
    if not wanted:
        return {}
    keys = folder / f"{stage}.txt"
    binary = folder / f"{stage}.bin"
    keys.write_text("".join(f"{v}\n" for v in wanted))
    print(f"Canonical BVGraph pass {stage}, {len(wanted)} requested sources", flush=True)
    partial = binary.with_suffix(".partial")
    census = stage == "roots"
    subprocess.run([*java, str(base), str(keys), str(partial), *(["--census"] if census else [])], check=True)
    output, counts = read_lists(partial, wanted, nodes, arcs, census)
    if census:
        write_json(folder / "census.json", counts)
    os.replace(partial, binary)
    return output


def next_frontier(table, seeds):
    successful = {source for source in seeds if table[source][1].size}
    reached = {int(dst) for source in successful for dst in table[source][1]}
    return reached - successful


def edge_answer(table, sources):
    # Materialize one field at a time in source/ordinal order; field boundaries are part of the schema.
    selected = [source for source in sorted(set(sources)) if table[source][1].size]
    digest = hashlib.sha256()
    for field in ("eid", "src", "dst"):
        for src in selected:
            first, dest = table[src]
            if field == "eid":
                col = np.arange(first, first + len(dest), dtype="<u8")
            elif field == "src":
                col = np.full(len(dest), src, dtype="<i4")
            else:
                col = dest.astype("<i4", copy=False)
            digest.update(col)
    witness = set(selected)
    for src in selected:
        witness.update(map(int, table[src][1]))
    return sorted(witness), sum(len(table[s][1]) for s in selected), digest.hexdigest()


def read_selected_urls(path, wanted, nodes):
    urls = {}
    seek = iter(sorted(wanted))
    next_id = next(seek, None)
    count = 0
    with gzip.open(path, "rb") as decompressed, io.BufferedReader(decompressed, 1 << 20) as stream:
        for node, row in enumerate(stream):
            if node == next_id:
                if not row.endswith(b"\n"):
                    raise ValueError("Unterminated selected URL row")
                urls[node] = row[:-1]
                next_id = next(seek, None)
            count += 1
    if count != nodes or next_id is not None:
        raise ValueError(f"URL source has {count} nodes, expected {nodes}")
    return urls


def node_digest(nodes, urls):
    digest = hashlib.sha256(np.asarray(nodes, dtype="<i4"))
    cumulative = 0
    offsets = [0]
    for node in nodes:
        cumulative += len(urls[node])
        offsets.append(cumulative)
    if cumulative >= 1 << 31:
        raise ValueError("Result exceeds signed 32-bit binary offsets")
    digest.update(np.asarray(offsets, dtype="<i4"))
    for node in nodes:
        digest.update(urls[node])
    return digest.hexdigest()


def topology(java, base, work, vectors, n, m):
    roots = {s for _, seeds in vectors.values() for s in seeds}
    table = extract(java, base, work, roots, n, m, "roots")
    fronts = {}
    for name, (depth, seeds) in vectors.items():
        if depth not in (1, 2):
            raise ValueError("Expected one or two hops")
        fronts[name] = next_frontier(table, seeds) if depth == 2 else set()
    more = set().union(*fronts.values()) - roots
    table.update(extract(java, base, work, more, n, m, "second"))
    return {
        name: edge_answer(table, set(seeds) | fronts[name])
        for name, (_, seeds) in vectors.items()
    }


def finish(topo, url_path, count):
    witness = {v for nodes, _, _ in topo.values() for v in nodes}
    print(f"Scanning original URLs once for {len(witness)} distinct witness nodes", flush=True)
    urls = read_selected_urls(url_path, witness, count)
    return {name: {"nodes": len(ids), "edges": n, "node_sha256": node_digest(ids, urls),
                   "edge_sha256": edge_hash}
            for name, (ids, n, edge_hash) in topo.items()}


def small_test(java):
    # First-depth seed 1 is dangling. At depth 2, the self-loop at 0 must not expand twice.
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        base = work / "tiny"
        base.with_suffix(".graph-txt").write_text("5\n0 1 2\n\n0 3\n4\n\n")
        subprocess.run([*java, "--encode-ascii", str(base), str(base)], check=True)
        url_bytes = [b"one", b"", b"\xff", b"\xe2\x82\xac", b"tail"]
        with gzip.open(base.with_suffix(".urls.gz"), "wb") as stream:
            stream.write(b"\n".join(url_bytes) + b"\n")
        vectors = {"two": [2, [0, 1]], "empty": [1, [1]], "late": [1, [3]]}
        topo = topology(java, base, work, vectors, 5, 6)
        if json.loads((work/"census.json").read_text()) != {"arcs": 6, "sum_dst": 10, "loops": 1}:
            raise ValueError("Canonical census differs from handwritten fixture")
        output = finish(topo, base.with_suffix(".urls.gz"), 5)
        expected = {
            "two": ([0,1,2,3], [0,1,2,3,4], [0,0,0,2,2], [0,1,2,0,3]),
            "empty": ([], [], [], []),
            "late": ([3,4], [5], [3], [4]),
        }
        for name, (ids, edges, src, dst) in expected.items():
            prefix = [0]
            for i in ids:
                prefix.append(prefix[-1]+len(url_bytes[i]))
            def packed(code, values):
                return struct.pack("<" + code * len(values), *values)
            node_bytes = packed("i", ids) + packed("i", prefix) + b"".join(url_bytes[i] for i in ids)
            edge_bytes = packed("Q", edges) + packed("i", src) + packed("i", dst)
            if output[name] != {"nodes":len(ids), "edges":len(edges),
                               "node_sha256":hashlib.sha256(node_bytes).hexdigest(),
                               "edge_sha256":hashlib.sha256(edge_bytes).hexdigest()}:
                raise ValueError(f"Handwritten tiny witness differs for {name}")
        _, _, high = edge_answer({3: (2**32 + 7, np.array([4], dtype=">i4"))}, [3])
        if high != hashlib.sha256(struct.pack("<Qii", 2**32 + 7, 3, 4)).hexdigest():
            raise ValueError("Ordinal truncation")
        return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--graph-only", action="store_true")
    args = parser.parse_args()
    java = [str(ROOT/"tools/jdk/bin/java"), "-Xmx640m", "-cp",
            str(ROOT/"build") + os.pathsep + (ROOT/"build/classpath").read_text().strip(), "Oracle"]
    if args.self_test:
        write_json(ROOT/"evidence/oracle-small.json", small_test(java))
        return
    base = ROOT/"data/uk-2007-05"
    work = ROOT/"build/oracle"
    work.mkdir(exist_ok=True)
    graph_sources = verify_source(base, ("graph", "properties"))
    vectors_path = ROOT/"evidence/cases.json"
    signature = {
        "case_sha256": digest_file(vectors_path), "sources": graph_sources,
        "oracle_sha256": digest_file(Path(__file__)), "java_sha256": digest_file(ROOT/"src/Oracle.java"),
    }
    checkpoint = work/"topology.json"
    stats = work/"topology-source.json"
    if checkpoint.is_file() and stats.is_file() and json.loads(stats.read_text()) == {
        **signature, "checkpoint_sha256": digest_file(checkpoint)
    }:
        topo = json.loads(checkpoint.read_text())
    else:
        vectors = json.loads(vectors_path.read_text())
        topo = topology(java, base, work, vectors, NODES, ARCS)
        write_json(checkpoint, topo)
        write_json(stats, {**signature, "checkpoint_sha256": digest_file(checkpoint)})
    census = json.loads((work/"census.json").read_text())
    if census["arcs"] != ARCS or census["loops"] != 21_563_679:
        raise ValueError("Canonical census differs from publisher statistics")
    write_json(ROOT/"evidence/census-oracle.json", census)
    if args.graph_only:
        return
    url_source = verify_source(base, ("urls.gz",))
    answers = finish(topo, base.with_suffix(".urls.gz"), NODES)
    out = ROOT/"evidence/oracle.json"
    write_json(out, answers)
    write_json(ROOT/"evidence/oracle-source.json", {**signature, "sources": {**graph_sources, **url_source},
               "oracle_output_sha256": digest_file(out), "nodes": NODES, "arcs": ARCS})
    print(f"Verified {len(answers)} complete canonical answers", flush=True)


if __name__ == "__main__":
    main()
