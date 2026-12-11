"""Download pinned official assets through Hugging Face and verify their hashes."""
import argparse
import hashlib
import json
from pathlib import Path
from huggingface_hub import hf_hub_download


def digest(path, algorithm='sha256', git=False):
    h = hashlib.new(algorithm)
    if git:
        h.update(f'blob {path.stat().st_size}\0'.encode())
    with path.open('rb') as stream:
        while block := stream.read(8 * 1024 * 1024):
            h.update(block)
    return h.hexdigest()


def valid_asset(path, info):
    return (path.is_file() and path.stat().st_size == info['size']
            and digest(path, info['algorithm'], info['algorithm'] == 'sha1') == info['hash'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='checkpoints/InternVLA-N1-w-NavDP')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    root = Path(args.root).resolve()
    manifest = json.loads(Path(__file__).with_name('assets.json').read_text())
    tasks = []
    for source in manifest['sources']:
        for info in source['files']:
            path = root / source['directory'] / info['name']
            if valid_asset(path, info):
                print('Verified', path.name, flush=True)
                continue
            if args.verify_only:
                raise ValueError(f'Missing/corrupt {path}')
            tasks.append((source, path, info))
    for source, path, info in tasks:
        downloaded = Path(hf_hub_download(
            repo_id=source['repo_id'], revision=source['revision'],
            filename=info['name'], local_dir=root / source['directory'],
            force_download=path.exists(),
        ))
        if not valid_asset(downloaded, info):
            raise ValueError(f"Downloaded asset differs from the pinned manifest: {downloaded}")
        print('Downloaded and verified', downloaded.name, flush=True)
    print('All official sizes and Git/LFS hashes verified.', flush=True)


if __name__ == '__main__':
    main()
