"""XNavDP adapter contracts without loading neural weights or a simulator."""
import math
from pathlib import Path
import unittest

import numpy as np
import yaml

from client_server.ws.model_server import PolicyServer, PolicyServerConfig
from client_server.ws.protocol.client import PolicyEvalClient, PolicyEvalClientConfig
from LivinPolicyLab.policy.XNavDP.backend import clip_pointgoal, pointnav_weights
from LivinPolicyLab.policy.XNavDP.model import Model
from LivinPolicyLab.policy.XNavDP.output import select_output
from LivinPolicyLab.utils.process_data import encode_image_bit


CONFIG = yaml.safe_load((Path(__file__).resolve().parents[1] / 'policy/XNavDP/deploy.yml').read_text())


def observation(encoded=False):
    image = np.zeros((8, 8, 3), np.uint8)
    image[..., 0] = 250
    return dict(task={'type': 'pointnav', 'pointgoal': [2., -1.]},
                state={'odometry': {'xy': [1., 2.], 'yaw': .5}},
                vision={'front': {'color': encode_image_bit(image) if encoded else image,
                                  'depth': np.ones((8, 8), np.float32)}})


class Backend:
    def reset(self):
        self.frames = []

    def predict(self, inputs):
        self.frames.append(inputs)
        return {'trajectory': [[.1, 0., .9], [.31, 0., -.4], [.8, 0., .2]]}


class OutputTests(unittest.TestCase):
    def test_checkpoint_exclusions_are_limited_to_unused_native_heads(self):
        weights = {'decoder.weight': 1, 'pixel_encoder.x': 2, 'image_encoder.x': 3,
                   'log_alpha': 4, 'critic_head.bias': 5}
        kept, ignored = pointnav_weights(weights, {'decoder.weight'})
        self.assertEqual(kept, {'decoder.weight': 1})
        self.assertEqual(len(ignored), 4)
        self.assertEqual(len(weights), 5)
        with self.assertRaises(ValueError):
            pointnav_weights({'decoder_typo.weight': 1}, {'decoder.weight'})

    def test_xyz_is_not_yaw_and_prefix_retains_native_points(self):
        result = select_output([[.1, 0., 2.], [.31, 0., 1.], [.8, 0., 0.]])
        self.assertEqual(result, dict(trajectory=[[.1, 0., 0.], [.31, 0., 0.]], stop=False))

    def test_reverse_does_not_request_a_half_turn(self):
        result = select_output([[-.1, 0., 0.], [-.31, 0., 0.], [-.8, 0., 0.]])
        np.testing.assert_allclose(result['trajectory'], [[-.1, 0., 0.], [-.31, 0., 0.]])

    def test_rotation_and_short_zero_outputs(self):
        result = select_output([[.1, .1, 0.], [.2, .2, 0.]])
        np.testing.assert_allclose(result['trajectory'], [[.1, .1, math.pi / 4]])
        for native in ([[.1, 0., 0.], [.2, 0., 0.]], [[0., 0., 9.], [0., 0., -9.]]):
            result = select_output(native)
            self.assertEqual(len(result['trajectory']), len(native))
            self.assertFalse(result['stop'])
            self.assertTrue(all(p[2] == 0 for p in result['trajectory']))

    def test_invalid_output_and_thresholds_fail(self):
        for bad in ([], [[0., 0.]], [[float('nan'), 0., 0.]]):
            with self.assertRaises(ValueError):
                select_output(bad)
        for distance, yaw in ((0., 15.), (.3, 0.), (.3, 181.), (float('inf'), 15.)):
            with self.assertRaises(ValueError):
                select_output([[0., 0., 0.]], distance, yaw)

    def test_native_goal_clipping_is_finite_at_zero(self):
        with np.errstate(all='raise'):
            np.testing.assert_allclose(clip_pointgoal(np.array([[0., 0., 0.], [30., 40., 0.],
                                                               [3., 4., 0.]])),
                                       [[0., 0., 0.], [15., 20., 0.], [3., 4., 0.]])

    def test_input_ownership_queue_missing_odometry_and_failure(self):
        backend = Backend()
        model = Model(CONFIG, backend=backend)
        obs = observation()
        model.update_obs(obs)
        obs['state']['odometry']['xy'][0] = 99.
        obs['vision']['front']['color'].fill(0)
        with self.assertRaises(ValueError):
            model.update_obs(obs)
        model.get_action()
        self.assertEqual(backend.frames[0]['odometry']['xy'], [1., 2.])
        self.assertEqual(int(backend.frames[0]['rgb'][0, 0, 0]), 250)
        with self.assertRaises(ValueError):
            model.get_action()
        missing = observation()
        del missing['state']
        with self.assertRaises(ValueError):
            model.update_obs(missing)
        def fail(inputs):
            raise RuntimeError('native inference failed')
        backend.predict = fail
        model.update_obs(observation())
        with self.assertRaisesRegex(RuntimeError, 'native inference failed'):
            model.get_action()


class WireTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_codec_ws_observations_reset_and_no_invented_stop(self):
        backend = Backend()
        model = Model(CONFIG, backend=backend)
        server = PolicyServer(model, PolicyServerConfig(host='127.0.0.1', port=0,
            observations=CONFIG['observations'], policy_name='XNavDP'))
        await server.start()
        self.addAsyncCleanup(server.stop)
        client = PolicyEvalClient(PolicyEvalClientConfig(url=server.url, evaluation_id='xnavdp',
                                                        max_connect_attempts=1))
        self.addAsyncCleanup(client.close)
        await client.connect()
        await client.reset(trial_id='one')
        obs = observation(encoded=True)
        result = (await client.infer(obs, trial_id='one')).payload['actions']
        self.assertEqual(result, dict(trajectory=[[.1, 0., 0.], [.31, 0., 0.]], stop=False))
        np.testing.assert_allclose(backend.frames[0]['rgb'][0, 0], [250, 0, 0], atol=2)
        self.assertEqual(backend.frames[0]['odometry'], obs['state']['odometry'])
        obs['task']['pointgoal'] = [0., 0.]
        result = (await client.infer(obs, trial_id='one', step=1)).payload['actions']
        self.assertFalse(result['stop'])
        await client.reset(trial_id='two')
        await client.infer(obs, trial_id='two')
        self.assertEqual(len(backend.frames), 1)


if __name__ == '__main__':
    unittest.main()
