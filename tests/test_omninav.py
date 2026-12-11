"""Language-adapter boundaries; these fixtures do not load the checkpoint."""
import math
import unittest

import numpy as np

from LivinPolicyLab.policy.OmniNav.model import Model, selected_action


def prediction(arrivals=None):
    return dict(waypoints_right_forward_m=[[0.3, 0.4]] * 5,
                predicted_heading_radians=[math.pi / 2] * 5,
                arrival_logits=[-1] * 5 if arrivals is None else arrivals)


class Backend:
    def __init__(self):
        self.resets = 0
        self.calls = []
        self.output = prediction()

    def reset(self):
        self.resets += 1
        self.calls.clear()

    def infer(self, images, odometry, instruction):
        self.calls.append((images, odometry, instruction))
        return self.output


class OmniNavTests(unittest.TestCase):
    def test_native_first_polar_action_and_all_head_stop(self):
        result = selected_action(prediction())
        np.testing.assert_allclose(result['trajectory'], [[0, .5, math.pi / 2]], atol=1e-8)
        self.assertFalse(result['stop'])
        self.assertFalse(selected_action(prediction([1, 1, -1, 1, 1]))['stop'])
        self.assertEqual(selected_action(prediction([0] * 5)), {'trajectory': [], 'stop': True})
        invalid = prediction()
        invalid['arrival_logits'][0] = float('nan')
        with self.assertRaises(ValueError):
            selected_action(invalid)

    def test_owned_rgb_history_stop_and_episode_reset(self):
        backend = Backend()
        model = Model({}, backend=backend)
        rgb = np.zeros((4, 6, 3), dtype=np.uint8)
        rgb[..., 0] = 255
        obs = dict(instruction='Go to the door', vision={
            name: {'color': rgb} for name in ('left', 'right', 'front')},
            state={'odometry': {'xy': [1., 2.], 'yaw': .2}})
        model.update_obs(obs)
        rgb[:] = 0
        model.get_action()
        np.testing.assert_array_equal(backend.calls[0][0]['front'][0, 0], [255, 0, 0])
        self.assertEqual(backend.calls[0][1], {'xy': [1., 2.], 'yaw': .2})
        self.assertEqual(backend.resets, 1)
        model.update_obs(obs)
        backend.output = prediction([1] * 5)
        self.assertTrue(model.get_action()['stop'])
        self.assertEqual(len(backend.calls), 2)
        with self.assertRaisesRegex(ValueError, 'STOP latched'):
            model.update_obs(obs)
        model.reset()
        self.assertIs(model.backend, backend)
        self.assertEqual(backend.resets, 2)
        model.update_obs({**obs, 'instruction': 'Another episode'})


if __name__ == '__main__':
    unittest.main()
