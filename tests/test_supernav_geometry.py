"""Online-depth geometry and tool checks; fixtures are not navigation scores."""

import math
from pathlib import Path
import unittest

import numpy as np
import yaml

from LivinPolicyLab.utils.depth_geometry import GeometrySettings, LocalGrid

from LivinPolicyLab.policy.SuperNav.geometry import validate_policy_config

VIEWS = ('front', 'right', 'back', 'left')


def room_observation():
    """Analytic RGB-D rays in a flat 8x8 m room, with no scene/backend access."""
    width, height = 320, 256
    k = np.array([[160., 0, (width - 1) / 2], [0, 160., (height - 1) / 2], [0, 0, 1.]])
    v, u = np.mgrid[:height, :width]
    rays = np.stack(((u - k[0, 2]) / 160, (v - k[1, 2]) / 160, np.ones_like(u)), axis=-1)
    vision = {}
    for name, yaw in zip(VIEWS, (0, -math.pi / 2, math.pi, math.pi / 2)):
        c, s = math.cos(yaw), math.sin(yaw)
        transform = np.eye(4)
        transform[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.array(
            [[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
        transform[:3, 3] = [0, 0, 1.2]
        directions = rays @ transform[:3, :3].T
        with np.errstate(divide='ignore', invalid='ignore'):
            floor = np.where(directions[:, :, 2] < 0, -1.2 / directions[:, :, 2], np.inf)
            walls = np.minimum(4 / np.abs(directions[:, :, 0]), 4 / np.abs(directions[:, :, 1]))
        depth = np.minimum(floor, walls).astype(np.float32)
        vision[name] = dict(color=np.full((height, width, 3), [200, 30, 10], dtype=np.uint8),
                            depth=depth, intrinsic_matrix=k.copy(), camera_to_base=transform)
    return dict(instruction='walk toward the doorway', vision=vision)


class GeometryTests(unittest.TestCase):
    def test_unknown_does_not_block_but_obstacles_and_corner_cuts_do(self):
        grid = LocalGrid(GeometrySettings.from_config(dict(map_radius_m=2, max_hop_m=1)))
        grid.finish()
        np.testing.assert_allclose(grid.route([1, 0])[-1], [1, 0])
        self.assertFalse(grid.free.any())  # Route permission is not observed-free evidence.
        # A short wall directly in front. Inflation must force an actual detour.
        grid.mark(grid.occupied, np.array([[.8, y] for y in np.arange(-.5, .51, .05)]))
        grid.finish()
        route = grid.route([1.5, 0])
        self.assertGreater(np.abs(route[:, 1]).max(), .8)
        for a, b in zip(grid.cells(route[:-1]), grid.cells(route[1:])):
            self.assertTrue(grid.walkable[b[1], b[0]])
            if np.all(a != b):
                self.assertTrue(grid.walkable[a[1], b[0]])
                self.assertTrue(grid.walkable[b[1], a[0]])

class GeometryDeploymentTests(unittest.TestCase):
    def test_deploy_rejects_mismatched_handshake_before_model_or_simulator_calls(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        from LivinPolicyLab.policy.SuperNav import deploy
        from LivinPolicyLab.utils.observation_config import policy_observations

        path, config = deploy.load_config()
        info = {'observations': policy_observations(config)}
        info['observations']['cameras']['front']['fields'] = ['color']
        client = SimpleNamespace(server_info=info, call=Mock())
        with patch.object(deploy, 'load_config', return_value=(path, config)):
            with self.assertRaisesRegex(ValueError, 'differ from the server handshake'):
                deploy.eval_one_episode(object(), client)
        client.call.assert_not_called()


class NativeConfigTests(unittest.TestCase):
    def test_legacy_and_missing_native_settings_fail_closed(self):
        from copy import deepcopy
        from LivinPolicyLab.policy.SuperNav.deploy import load_config
        _, original = load_config()
        self.assertEqual(validate_policy_config(original).robot_radius_m, .135)
        for key, value in [('native_geometry', False), ('native_skills', False),
                           ('movement', 'primitive'), ('geometry_backend', 'depth')]:
            for missing in (False, True):
                with self.subTest(key=key, missing=missing):
                    config = deepcopy(original)
                    if missing:
                        config.pop(key)
                    else:
                        config[key] = value
                    with self.assertRaisesRegex(ValueError, 'legacy adapters were removed'):
                        validate_policy_config(config)

class NativeLauncherTests(unittest.TestCase):
    def test_launcher_requires_skills_and_continuation(self):
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from LivinPolicyLab.policy.SuperNav import agent_runner, deploy
        _, config = deploy.load_config()
        config['source_path'] = str(Path(__file__).resolve().parents[1]/'.model-sources/SuperNav')
        with TemporaryDirectory() as folder:
            root = Path(folder)
            config_path = root/'deploy.yml'
            config_path.write_text(yaml.safe_dump(config))
            instruction = root/'instruction.txt'
            instruction.write_text('walk toward the doorway')
            agent = Mock()
            def prepare(**kwargs):
                project = root/'project'
                (project/'.codex_home').mkdir(parents=True)
                (project/'.codex_home/config.toml').write_text('shell_tool = true')
                (project/'.native_skill_full_access').touch()
                return project
            agent.prepare_project.side_effect = prepare
            result = SimpleNamespace(returncode=0, duration_s=.01, session_id='fixture')
            with patch('supernav.runtime.codex_agent.CodexAgent', return_value=agent), \
                    patch('LivinPolicyLab.policy.SuperNav.continuation.run_stage_session', return_value=result) as run:
                code = agent_runner.main(['--config', str(config_path), '--bridge-port', '12345',
                                          '--run-dir', str(root/'run'), '--instruction-file', str(instruction)])
            self.assertEqual(code, 0)
            args = agent.prepare_project.call_args.kwargs
            self.assertEqual(args['arm_cfg']['skill_mode'], 'native')
            self.assertIn('--skill-snapshot', args['config']['_mcp_launch']['args'])
            self.assertIn('complete Skills', run.call_args.kwargs['prompt'])
            self.assertEqual((root/'project/.codex_home/config.toml').read_text(), 'shell_tool = false')
            agent.run.assert_not_called()
