"""Pinned downloads must repair corruption and verify before reporting success."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from policy.InternVLAN1NavDP import prepare_assets


class AssetTests(unittest.TestCase):
    def test_download_repair_and_offline_verification(self):
        content = b'weights'
        manifest = {'sources': [{
            'repo_id': 'official/model', 'revision': 'pinned-revision',
            'directory': 'checkpoint', 'files': [{
                'name': 'weights.bin', 'size': len(content), 'algorithm': 'sha256',
                'hash': hashlib.sha256(content).hexdigest(),
            }],
        }]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / 'checkpoint/weights.bin'

            def download(**kwargs):
                self.assertEqual(kwargs['repo_id'], 'official/model')
                self.assertEqual(kwargs['revision'], 'pinned-revision')
                self.assertEqual(Path(kwargs['local_dir']) / kwargs['filename'], target)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
                return str(target)

            with patch.object(Path, 'read_text', return_value=json.dumps(manifest)), \
                 patch.object(prepare_assets, 'hf_hub_download', side_effect=download) as fetch:
                with patch('sys.argv', ['assets', '--root', directory]):
                    prepare_assets.main()
                    self.assertFalse(fetch.call_args.kwargs['force_download'])
                    target.write_bytes(b'corrupt')
                    prepare_assets.main()
                    self.assertTrue(fetch.call_args.kwargs['force_download'])
                fetch.reset_mock()
                with patch('sys.argv', ['assets', '--root', directory, '--verify-only']):
                    prepare_assets.main()
                    target.write_bytes(b'corrupt')
                    with self.assertRaisesRegex(ValueError, 'Missing/corrupt'):
                        prepare_assets.main()
                fetch.assert_not_called()

    def test_git_blob_hash_includes_header(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json'
            path.write_bytes(b'{}')
            info = {'size': 2, 'algorithm': 'sha1',
                    'hash': hashlib.sha1(b'blob 2\0{}').hexdigest()}
            self.assertTrue(prepare_assets.valid_asset(path, info))
            path.write_bytes(b'[]')
            self.assertFalse(prepare_assets.valid_asset(path, info))
