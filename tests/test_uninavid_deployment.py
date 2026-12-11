"""Verify UniNaVid asset preparation and native action cadence."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from policy.UniNaVid.prepare_assets import prepare
import numpy as np
from LivinPolicyLab.policy.UniNaVid.model import Model
from LivinPolicyLab.utils.process_data import encode_image_bit
from client_server.ws.model_server import PolicyServer, PolicyServerConfig
from client_server.ws.protocol.client import PolicyEvalClient, PolicyEvalClientConfig
from client_server.ws.protocol.exceptions import WsError

class AssetPreparationTests(unittest.TestCase):
    def test_pinned_processor_copy_and_corrupt_reuse_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            relative = 'processor/clip-patch14-224/preprocessor_config.json'
            native_file = root / 'source/uninavid' / relative
            native_file.parent.mkdir(parents=True)
            content = b'{"size":224}'
            native_file.write_bytes(content)
            manifest = {'files': {relative: {
                'size': len(content), 'sha256': hashlib.sha256(content).hexdigest()
            }}, 'additional_sources': {}}
            with patch('policy.UniNaVid.prepare_assets.json.loads', return_value=manifest):
                prepare(root / 'weights', root / 'source')
                copied = root / 'weights' / relative
                self.assertEqual(copied.read_bytes(), content)
                copied.write_bytes(b'x' * len(content))
                with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                    prepare(root / 'weights', root / 'source')
                self.assertEqual(copied.read_bytes(), b'x' * len(content))


class NativeCadenceWireTests(unittest.IsolatedAsyncioTestCase):
    async def test_encoded_rgb_queue_error_and_two_episode_resets(self):
        class Backend:
            def __init__(self):
                self.outputs = iter(('forward left ignored', 'stop', 'bad', 'right'))
                self.calls = []
                self.resets = 0
            def reset(self):
                self.resets += 1
            def generate(self, frames, instruction):
                self.calls.append([int(frame[0, 0, 0]) for frame in frames])
                return next(self.outputs)
        backend = Backend()
        model = Model({'observation_fields': {
            'rgb': ['vision', 'front', 'color'], 'instruction': ['instruction']
        }}, backend=backend)
        server = PolicyServer(model, PolicyServerConfig(host='127.0.0.1', port=0))
        await server.start()
        self.addAsyncCleanup(server.stop)
        client = PolicyEvalClient(PolicyEvalClientConfig(
            url=server.url, evaluation_id='uninavid-cadence', max_connect_attempts=1,
            request_timeout_s=2, close_timeout_s=2))
        self.addAsyncCleanup(client.close)
        await client.connect()
        def obs(value):
            return {'instruction': 'go', 'vision': {'front': {'color': encode_image_bit(
                np.full((8, 8, 3), value, dtype=np.uint8))}}}
        await client.reset(trial_id='episode-0')
        results = []
        for step in range(3):
            response = await client.infer(obs(step + 1), trial_id='episode-0', step=step)
            results.append(response.payload['actions'])
        self.assertEqual(results[0]['trajectory'], [[0.25, 0.0, 0.0]])
        self.assertAlmostEqual(results[1]['trajectory'][0][2], np.pi / 6)
        self.assertEqual(results[2], {'trajectory': [], 'stop': True})
        self.assertEqual(backend.calls, [[1], [2, 3]])
        with self.assertLogs('client_server.ws.model_server', level='ERROR'):
            with self.assertRaisesRegex(WsError, 'has stopped'):
                await client.infer(obs(4), trial_id='episode-0', step=3)
        await client.reset(trial_id='episode-1')
        with self.assertLogs('client_server.ws.model_server', level='ERROR'):
            with self.assertRaisesRegex(WsError, 'invalid Uni-NaVid'):
                await client.infer(obs(4), trial_id='episode-1', step=0)
        await client.reset(trial_id='episode-2')
        response = await client.infer(obs(5), trial_id='episode-2', step=0)
        self.assertAlmostEqual(response.payload['actions']['trajectory'][0][2], -np.pi / 6)
        self.assertEqual(backend.calls, [[1], [2, 3], [4], [5]])
        self.assertGreaterEqual(backend.resets, 4)


if __name__ == '__main__':
    unittest.main()
