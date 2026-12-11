"""Fetch the official Torch 2.5 / CPython 3.10 FlashAttention wheel."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import time
from urllib.request import Request, urlopen
from .prepare_assets import digest

NAME = 'flash_attn-2.7.4.post1+cu12torch2.5cxx11abiFALSE-cp310-cp310-linux_x86_64.whl'
URL = 'https://api.github.com/repos/Dao-AILab/flash-attention/releases/assets/224783508'
SIZE = 187797312
# Computed from the official release download, 2026-10-22; release API has no digest.
SHA256 = 'b267f80a08e516292cdd748056a2178a45b8abedf7fca123292eb17c21c8c87c'


def main():
    root = Path(__file__).resolve().parents[2]
    target = Path(os.environ.get('JANUSVLN_FLASH_WHEEL', str(root / 'checkpoints/JanusVLN/runtime' / NAME)))
    if target.exists():
        if target.stat().st_size != SIZE or digest(target) != SHA256:
            raise ValueError('Existing FlashAttention wheel failed size/SHA-256 verification')
        print('Verified FlashAttention official wheel')
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(Request(URL, headers={'Accept': 'application/octet-stream'}), timeout=60) as response:
        resolved = response.url
    partial = target.with_suffix('.partial')
    with partial.open('wb') as stream:
        stream.truncate(SIZE)
    fd = os.open(partial, os.O_RDWR)
    chunk = 1024 * 1024
    def fetch(first):
        last = min(first + chunk, SIZE) - 1
        for attempt in range(6):
            try:
                with urlopen(Request(resolved, headers={'Range': f'bytes={first}-{last}'}), timeout=90) as response:
                    if response.status != 206 or response.headers.get('Content-Range') != f'bytes {first}-{last}/{SIZE}':
                        raise RuntimeError('Invalid range response')
                    data = response.read(last - first + 2)
                if len(data) != last - first + 1 or os.pwrite(fd, data, first) != len(data):
                    raise RuntimeError('Incomplete range')
                return
            except Exception as exc:
                if attempt == 5:
                    raise RuntimeError(f'FlashAttention download: {type(exc).__name__}') from None
                time.sleep(min(2 ** attempt, 10))
    try:
        with ThreadPoolExecutor(max_workers=16) as pool:
            list(pool.map(fetch, range(0, SIZE, chunk)))
    finally:
        os.close(fd)
    if digest(partial) != SHA256:
        raise ValueError('FlashAttention wheel SHA-256 mismatch')
    partial.replace(target)
    print('Verified FlashAttention official wheel')


if __name__ == '__main__':
    main()
