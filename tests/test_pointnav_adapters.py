"""PointNav through real WS reset/observation/action requests, with inference fixtures."""
import unittest
import numpy as np

from client_server.ws.model_server import PolicyServer, PolicyServerConfig
from client_server.ws.protocol.client import PolicyEvalClient, PolicyEvalClientConfig
from LivinPolicyLab.utils.process_data import encode_image_bit


class PointNavWireTests(unittest.IsolatedAsyncioTestCase):
    async def test_navdp_pointgoal_rgb_stop_and_reset_contract(self):
        from LivinPolicyLab.policy.NavDP.model import Model
        class Native:
            def reset(self):
                self.frames = []
            def predict(self, inputs):
                self.frames.append(inputs)
                return {'trajectory': [[.1, 0., 0.], [.31, 0., 0.], [.7, 0., 0.]]}
        native = Native()
        model = Model({'observation_fields': {'rgb': ['vision', 'front', 'color'],
            'depth': ['vision', 'front', 'depth'], 'pointgoal': ['task', 'pointgoal'],
            'camera_to_base': ['vision', 'front', 'camera_to_base']}}, backend=native)
        observations = {'cameras': {'front': {'fields': ['color', 'depth', 'camera_to_base']}}, 'task': ['pointgoal']}
        server = PolicyServer(model, PolicyServerConfig(host='127.0.0.1', port=0, observations=observations))
        await server.start()
        self.addAsyncCleanup(server.stop)
        client = PolicyEvalClient(PolicyEvalClientConfig(url=server.url, evaluation_id='pointnav', max_connect_attempts=1))
        self.addAsyncCleanup(client.close)
        await client.connect()
        rgb = np.zeros((8, 8, 3), dtype=np.uint8); rgb[..., 0] = 250
        # OpenCV camera to forward/left/up base, co-located for this fixture.
        transform = np.eye(4); transform[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
        obs = {'task': {'type': 'pointnav', 'pointgoal': [2., -1.]}, 'vision': {'front': {
            'color': encode_image_bit(rgb), 'depth': np.ones((8, 8), np.float32), 'camera_to_base': transform}}}
        await client.reset(trial_id='one')
        response = await client.infer(obs, trial_id='one')
        self.assertEqual(response.payload['actions'], {'trajectory': [[.1, 0., 0.], [.31, 0., 0.]], 'stop': False})
        np.testing.assert_allclose(native.frames[0]['pointgoal'], [2., -1.])
        np.testing.assert_allclose(native.frames[0]['rgb'][0, 0], [250, 0, 0], atol=2)
        obs['task']['pointgoal'] = [0., 0.]
        response = await client.infer(obs, trial_id='one', step=1)
        self.assertFalse(response.payload['actions']['stop'])  # No invented distance stop.
        await client.reset(trial_id='two')
        await client.infer(obs, trial_id='two')
        self.assertEqual(len(native.frames), 1)

    async def test_omninav_fast_uses_goal_odometry_and_first_action_without_invented_stop(self):
        from LivinPolicyLab.policy.OmniNavPointNav.model import Model
        class Native:
            def reset(self):
                self.frames = []
            def predict(self, inputs):
                self.frames.append(inputs)
                return dict(waypoints=[[1., 0.]] * 5, headings=[np.pi / 2] * 5, arrivals=[100.] * 5)
        native = Native()
        fields = {'pointgoal': ['task', 'pointgoal'], 'odometry': ['state', 'odometry'],
                  'rgb': ['vision', 'front', 'color'], 'left_rgb': ['vision', 'left', 'color'],
                  'right_rgb': ['vision', 'right', 'color']}
        model = Model({'observation_fields': fields}, backend=native)
        contract = {'cameras': {name: {'fields': ['color']} for name in ('front', 'left', 'right')},
                    'task': ['pointgoal'], 'state': ['odometry']}
        server = PolicyServer(model, PolicyServerConfig(host='127.0.0.1', port=0, observations=contract))
        await server.start(); self.addAsyncCleanup(server.stop)
        client = PolicyEvalClient(PolicyEvalClientConfig(url=server.url, evaluation_id='fast-pointnav', max_connect_attempts=1))
        self.addAsyncCleanup(client.close); await client.connect()
        image = encode_image_bit(np.zeros((8, 8, 3), dtype=np.uint8))
        obs = dict(task={'type': 'pointnav', 'pointgoal': [0., 0.]},
                   state={'odometry': {'xy': [2., 1.], 'yaw': .5}},
                   vision={name: {'color': image} for name in ('front', 'left', 'right')})
        await client.reset(trial_id='one')
        result = (await client.infer(obs, trial_id='one')).payload['actions']
        self.assertFalse(result['stop'])  # Fast arrival heads are not a native STOP decision.
        np.testing.assert_allclose(result['trajectory'], [[0., .3, np.pi / 2]], atol=1e-8)
        self.assertEqual(native.frames[0]['odometry'], obs['state']['odometry'])
        await client.reset(trial_id='two')
        await client.infer(obs, trial_id='two')
        self.assertEqual(len(native.frames), 1)
