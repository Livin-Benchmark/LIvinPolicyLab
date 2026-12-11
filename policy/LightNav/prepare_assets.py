"""Download the pinned official LightNav-0 snapshot and verify every asset."""
import argparse
import json
from pathlib import Path
from scripts.verify_model_assets import verify_assets


def prepare(root):
    root = Path(root)
    manifest = json.loads(Path(__file__).with_name('assets.json').read_text())
    missing = [name for name in manifest['files'] if not (root / name).is_file()]
    if missing:
        from huggingface_hub import snapshot_download
        snapshot_download(
            repo_id='LightOriginsHQ/LightNav-0',
            revision=manifest['checkpoint_revision'],
            local_dir=str(root), allow_patterns=missing,
        )
    count = verify_assets(root, manifest)
    print(f'Verified {count} official LightNav-0 files at {root}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    prepare(parser.parse_args().root)
