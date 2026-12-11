"""Reuse verified Uni-NaVid assets; download only missing pinned files."""
import argparse
import json
from pathlib import Path
import shutil
from urllib.request import urlopen

from scripts.verify_model_assets import verify_assets


def prepare(root, source):
    root, source = Path(root), Path(source)
    manifest = json.loads(Path(__file__).with_name('assets.json').read_text())
    processor_prefix = 'processor/clip-patch14-224/'
    missing_checkpoint = [
        name for name in manifest['files']
        if not (root / name).exists()
        and not name.startswith(processor_prefix)
        and name not in manifest['additional_sources']
    ]
    if missing_checkpoint:
        from huggingface_hub import snapshot_download
        snapshot_download(
            repo_id='Jzzhang/Uni-NaVid', revision=manifest['checkpoint_revision'],
            local_dir=str(root), allow_patterns=missing_checkpoint,
        )
    for name in manifest['files']:
        destination = root / name
        if destination.exists():
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        if name.startswith(processor_prefix):
            shutil.copyfile(source / 'uninavid' / name, destination)
        elif name in manifest['additional_sources']:
            # Atomic completion; a partial download cannot masquerade as an asset.
            temporary = destination.with_suffix(destination.suffix + '.download')
            with urlopen(manifest['additional_sources'][name]) as response, temporary.open('wb') as output:
                shutil.copyfileobj(response, output, length=8 * 1024 * 1024)
            temporary.replace(destination)
    count = verify_assets(root, manifest)
    print(f'Verified {count} pinned Uni-NaVid assets at {root}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--source', required=True)
    args = parser.parse_args()
    prepare(args.root, args.source)
