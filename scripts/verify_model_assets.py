"""Check local model assets against a versioned size/SHA-256 manifest."""

import argparse
import hashlib
import json
from pathlib import Path


def verify_assets(root, manifest):
    root = Path(root)
    files = manifest["files"]
    if not files:
        raise ValueError("asset manifest is empty")
    for name, expected in files.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"manifest paths must be relative: {name}")
        path = root / relative
        if not path.is_file() or path.stat().st_size != expected["size"]:
            raise ValueError(f"missing file or size mismatch: {name}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {name}")
    return len(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    count = verify_assets(args.root, manifest)
    print(f"Verified {count} files; checkpoint revision {manifest['checkpoint_revision']}")


if __name__ == "__main__":
    main()
