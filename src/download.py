"""Resume an ordinary HTTP Range download of the two public crawl artifacts."""
import argparse
import concurrent.futures
import hashlib
import os
from pathlib import Path
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1] / 'data'
BASE = 'http://data.law.di.unimi.it/webdata/uk-2007-05/'
FILES = {
    'graph': (751705569, '2ee454bf05cf0943abcaec2a9d4d33b5'),
    'urls.gz': (1049456097, '0b4d0347b2ed73bdf86f06a0b225f8b2'),
}
BLOCK = 16 << 20


def fetch(ext, workers):
    name = 'uk-2007-05.' + ext
    size, digest = FILES[ext]
    dest = ROOT / name
    if dest.exists():
        with dest.open('rb') as f:
            if hashlib.file_digest(f, 'md5').hexdigest() != digest:
                raise ValueError(f'invalid existing {name}')
        return
    part = ROOT / (name + '.part')
    state = ROOT / (name + '.ranges')
    state.mkdir(exist_ok=True)
    startfile = state / 'prefix'
    if not startfile.exists():
        startfile.write_text(str(part.stat().st_size if part.exists() else 0))
    prefix = int(startfile.read_text())
    fd = os.open(part, os.O_RDWR | os.O_CREAT, 0o644)
    os.ftruncate(fd, size)

    def read_part(start):
        done = state / str(start)
        if done.exists():
            return
        end = min(size, start + BLOCK) - 1
        for attempt in range(4):
            try:
                request = urllib.request.Request(BASE + name, headers={'Range': f'bytes={start}-{end}'})
                with urllib.request.urlopen(request, timeout=45) as r:
                    if r.status != 206 or r.headers['Content-Range'] != f'bytes {start}-{end}/{size}':
                        raise ValueError(f'unexpected range {r.status} {r.headers}')
                    pos = start
                    while block := r.read(256 << 10):
                        if pos + len(block) > end + 1 or os.pwrite(fd, block, pos) != len(block):
                            raise OSError('short write or range overflow')
                        pos += len(block)
                    if pos != end + 1:
                        raise OSError('incomplete range')
                os.fdatasync(fd)
                done.touch()
                print(name, start, end, flush=True)
                return
            except (OSError, ValueError):
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
    try:
        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            list(pool.map(read_part, range(prefix, size, BLOCK)))
    finally:
        os.close(fd)
    with part.open('rb') as f:
        if hashlib.file_digest(f, 'md5').hexdigest() != digest:
            raise ValueError(f'publisher checksum mismatch for {name}')
    os.replace(part, dest)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('ext', choices=FILES)
    p.add_argument('--workers', type=int, default=4)
    a = p.parse_args()
    ROOT.mkdir(exist_ok=True)
    fetch(a.ext, a.workers)
