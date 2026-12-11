"""Janus native action boundary, history sampling and episode state."""
import unittest
import math
from types import SimpleNamespace
import numpy as np
from LivinPolicyLab.policy.JanusVLN.model import Model
from LivinPolicyLab.policy.JanusVLN.backend import history_indices, JanusVLNBackend
from LivinPolicyLab.utils.process_data import encode_image_bit
from client_server.ws.model_server import PolicyServer, PolicyServerConfig
from client_server.ws.protocol.client import PolicyEvalClient, PolicyEvalClientConfig
from client_server.ws.protocol.exceptions import WsError


FIELDS = {'rgb': ['vision', 'front', 'color'], 'instruction': ['instruction']}


def obs(value=1, instruction='find the door', *, encoded=False):
    rgb = np.full((8, 8, 3), value, dtype=np.uint8)
    return {'vision': {'front': {'color': encode_image_bit(rgb) if encoded else rgb}}, 'instruction': instruction}


class Backend:
    def __init__(self, *outputs):
        self.outputs = iter(outputs)
        self.calls = []
    def reset(self):
        self.frames = []
    def generate(self, rgb, instruction):
        self.frames.append(int(rgb[0, 0, 0]))
        self.calls.append((list(self.frames), instruction))
        return next(self.outputs)


class JanusTests(unittest.TestCase):
    def test_history_sampling(self):
        self.assertEqual(history_indices(1), [0])
        self.assertEqual(history_indices(9), list(range(9)))
        self.assertEqual(history_indices(17), list(range(0, 17, 2)))
        self.assertEqual(history_indices(400), [0,49,99,149,199,249,299,349,399])

    def test_actions_passive_updates_and_stop(self):
        b = Backend('MOVE_FORWARD', 'TURN_LEFT', 'TURN_RIGHT', 'STOP')
        m = Model({'observation_fields': FIELDS}, backend=b)
        m.update_obs(obs(1)); m.update_obs(obs(2))
        self.assertEqual(m.get_action(), {'trajectory': [[.25, 0., 0.]], 'stop': False})
        self.assertEqual(b.frames, [2])
        with self.assertRaises(ValueError): m.get_action()
        for text, yaw in [('left', math.pi/12), ('right', -math.pi/12)]:
            m.update_obs(obs(3))
            self.assertAlmostEqual(m.get_action()['trajectory'][0][2], yaw)
        m.update_obs(obs(4))
        self.assertEqual(m.get_action(), {'trajectory': [], 'stop': True})
        with self.assertRaises(ValueError): m.update_obs(obs())

    def test_errors_reset_and_instruction_boundary(self):
        for bad in ['stop', ' STOP', 'MOVE_FORWARD\n', '', None, 'TURN_LEFT STOP']:
            b = Backend(bad)
            m = Model({'observation_fields': FIELDS}, backend=b)
            m.update_obs(obs())
            with self.assertRaises(ValueError): m.update_obs(obs(instruction='other'))
            with self.assertRaises(ValueError): m.get_action()
            self.assertEqual(b.frames, [])
            self.assertIsNone(m.instruction)

    def test_native_reset_retains_weights_clears_spatial_cache(self):
        b = JanusVLNBackend.__new__(JanusVLNBackend)
        native = SimpleNamespace(past_key_values_vggt=object(), rope_deltas=object())
        b.inference = SimpleNamespace(model=native)
        b.frames=[object()]; b.steps=20
        b.reset(); b.reset()
        self.assertIs(b.inference.model, native)
        self.assertIsNone(native.past_key_values_vggt)
        self.assertIsNone(native.rope_deltas)
        self.assertEqual(b.frames, [])
        self.assertEqual(b.steps, 0)


class JanusWireTests(unittest.IsolatedAsyncioTestCase):
    async def test_encoded_rgb_error_stop_and_two_resets(self):
        b = Backend('MOVE_FORWARD', 'bad', 'STOP')
        model = Model({'observation_fields': FIELDS}, backend=b)
        server = PolicyServer(model, PolicyServerConfig(host='127.0.0.1', port=0))
        await server.start(); self.addAsyncCleanup(server.stop)
        client = PolicyEvalClient(PolicyEvalClientConfig(url=server.url, evaluation_id='janus-fixture', max_connect_attempts=1, request_timeout_s=2))
        self.addAsyncCleanup(client.close); await client.connect()
        await client.reset(trial_id='first')
        result = await client.infer(obs(20, encoded=True), trial_id='first')
        self.assertFalse(result.payload['actions']['stop'])
        self.assertEqual(b.frames,[20])
        with self.assertLogs('client_server.ws.model_server', level='ERROR'):
            with self.assertRaises(WsError): await client.infer(obs(encoded=True), trial_id='first')
        await client.reset(trial_id='second'); await client.reset(trial_id='second')
        result = await client.infer(obs(30, 'other', encoded=True), trial_id='second')
        self.assertEqual(result.payload['actions'], {'trajectory': [], 'stop': True})
        self.assertEqual(b.calls[-1], ([30], 'other'))
