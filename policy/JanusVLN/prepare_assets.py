"""Download immutable ModelScope files, resume partials and verify every SHA-256."""
import argparse
import fcntl
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time
from urllib.parse import quote
from urllib.request import Request, urlopen


def prepare_ranges(root, manifest, workers=16):
    """Journal verified ranges; use one writer per root, final full-file SHA."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    chunk = 4 * 1024 * 1024
    for name, expected in manifest['files'].items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Invalid manifest path')
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        size, sha = expected['size'], expected['sha256']
        if target.exists() and target.stat().st_size == size and digest(target) == sha:
            print(f'Verified existing {name}', flush=True)
            continue
        if size < chunk:
            prepare(root, dict(manifest, files={name: expected}), 1)
            continue
        part = target.with_name(name + '.ranges')
        journal = target.with_name(name + '.ranges.json')
        completed = json.loads(journal.read_text()) if journal.exists() else {}
        if not part.exists():
            completed = {}
            with part.open('wb') as stream:
                stream.truncate(size)
        if part.stat().st_size != size:
            raise ValueError(f'Wrong partial size: {part}')
        fd = os.open(part, os.O_RDWR)
        url = ('https://modelscope.cn/models/' + manifest['checkpoint_repository']
               + '/resolve/' + expected['revision'] + '/' + quote(name, safe='/'))
        def fetch(first):
            last = min(size, first + chunk) - 1
            key = str(first)
            if key in completed:
                data = os.pread(fd, last - first + 1, first)
                if hashlib.sha256(data).hexdigest() == completed[key]:
                    return key, completed[key]
            for attempt in range(8):
                try:
                    with urlopen(Request(url, headers={'Range': f'bytes={first}-{last}'}), timeout=90) as response:
                        if response.status != 206 or response.headers.get('Content-Range') != f'bytes {first}-{last}/{size}':
                            raise RuntimeError('Invalid range response')
                        data = response.read(last - first + 2)
                    if len(data) != last - first + 1:
                        raise RuntimeError('Incomplete range')
                    if os.pwrite(fd, data, first) != len(data):
                        raise RuntimeError('Incomplete write')
                    return key, hashlib.sha256(data).hexdigest()
                except Exception as exc:
                    if attempt == 7:
                        raise RuntimeError(f'{name} range {first}: {type(exc).__name__}') from None
                    time.sleep(min(2 ** attempt, 10))
        from concurrent.futures import as_completed
        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(fetch, first) for first in range(0, size, chunk)]
                for future in as_completed(futures):
                    key, checksum = future.result()
                    completed[key] = checksum
                    temporary = journal.with_suffix('.tmp')
                    temporary.write_text(json.dumps(completed))
                    temporary.replace(journal)
                    if len(completed) % 64 == 0:
                        print(f'{name}: {min(size, len(completed)*chunk)}/{size} bytes', flush=True)
        finally:
            os.close(fd)
        if digest(part) != sha:
            raise ValueError(f'SHA-256 mismatch: {name}')
        part.replace(target)
        journal.unlink()
        print(f'Verified {name}', flush=True)


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            sha.update(block)
    return sha.hexdigest()


def prepare(root, manifest, workers=4):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)

    def fetch(item):
        name, expected = item
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError(f'Invalid manifest path: {name}')
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        size, sha = expected['size'], expected['sha256']
        if target.is_file() and target.stat().st_size == size and digest(target) == sha:
            print(f'Verified existing {name}', flush=True)
            return
        part = target.with_name(target.name + '.partial')
        url = ('https://modelscope.cn/models/' + manifest['checkpoint_repository']
               + '/resolve/' + expected['revision'] + '/' + quote(name, safe='/'))
        for attempt in range(6):
            offset = part.stat().st_size if part.exists() else 0
            if offset > size:
                raise ValueError(f'Oversized partial: {part}')
            try:
                if offset < size:
                    headers = {'Range': f'bytes={offset}-'} if offset else {}
                    with urlopen(Request(url, headers=headers), timeout=120) as response:
                        if response.status == 206:
                            required = f'bytes {offset}-{size-1}/{size}'
                            if response.headers.get('Content-Range') != required:
                                raise ValueError(f'Unexpected Content-Range for {name}')
                        elif response.status == 200:
                            offset = 0  # Server ignored Range; safely restart this partial.
                        else:
                            raise ValueError(f'HTTP {response.status} for {name}')
                        print(f'Downloading {name} from {offset}/{size}', flush=True)
                        with part.open('ab' if offset else 'wb') as stream:
                            while block := response.read(8 * 1024 * 1024):
                                stream.write(block)
                                offset += len(block)
                                if offset > size:
                                    raise ValueError(f'Oversized download: {name}')
                    if offset != size:
                        raise ValueError(f'Incomplete download: {name}: {offset}/{size}')
                if digest(part) != sha:
                    raise ValueError(f'SHA-256 mismatch: {name}; inspect/remove partial before retry')
                part.replace(target)
                print(f'Verified {name} ({size} bytes)', flush=True)
                return
            except ValueError:
                raise
            except Exception as exc:
                # Do not print signed CDN URLs or transport credentials.
                print(f'Retry {name}: {type(exc).__name__}, attempt {attempt + 1}', flush=True)
                if attempt == 5:
                    raise RuntimeError(f'Failed to prepare {name}: {type(exc).__name__}') from None
                time.sleep(min(2 ** attempt, 20))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(fetch, manifest['files'].items()))
    print(f"Verified all {len(manifest['files'])} {manifest['model']} files", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, default=Path(__file__).with_name('assets.json'))
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--ranges', action='store_true')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    runner = prepare_ranges if args.ranges else prepare
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / '.download.lock').open('w') as lock:
        print(f'Waiting for exclusive asset lock: {args.root}', flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
        runner(args.root, json.loads(args.manifest.read_text()), args.workers)


if __name__ == '__main__':
    main()
