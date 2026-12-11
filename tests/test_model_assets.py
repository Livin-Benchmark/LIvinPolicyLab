import hashlib
from pathlib import Path
import tempfile
import unittest

from scripts.verify_model_assets import verify_assets


class AssetVerificationTests(unittest.TestCase):
    def test_detects_same_size_corruption_and_missing_assets(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weight.bin"
            path.write_bytes(b"original")
            manifest = {"files": {
                "weight.bin": {"size": 8, "sha256": hashlib.sha256(b"original").hexdigest()}
            }}
            self.assertEqual(verify_assets(directory, manifest), 1)
            path.write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                verify_assets(directory, manifest)
            path.unlink()
            with self.assertRaisesRegex(ValueError, "missing file"):
                verify_assets(directory, manifest)

    def test_rejects_empty_and_parent_directory_manifests(self):
        with tempfile.TemporaryDirectory() as directory:
            for manifest in ({"files": {}}, {"files": {"../weight.bin": {}}}):
                with self.subTest(manifest=manifest), self.assertRaises(ValueError):
                    verify_assets(directory, manifest)


if __name__ == "__main__":
    unittest.main()
