"""Native RUA/IK contract tests; the transport fixture is not a physics evaluation."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
import importlib.util
import threading
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

NATIVE = all(importlib.util.find_spec(name) is not None for name in ('uni_robot_agent', 'pinocchio', 'pink'))
if NATIVE:
    from LivinPolicyLab.policy.OpenRUA.ik import G1IK, ARM_NAMES
    from LivinPolicyLab.policy.OpenRUA.backend import G1Backend
    from uni_robot_agent.services.environment.contracts import EpisodeInfo, JointCommand, JointTarget, StepRequest
    from uni_robot_agent.services.environment.client import EnvironmentClient, EnvironmentRequestError
    from uni_robot_agent.services.environment.service import EnvironmentService
    from uni_robot_agent.services.environment.routes import build_router
    from uni_robot_agent.services.hosting import HttpServer, create_app
    from uni_robot_agent.artifacts.store import ArtifactStore
    from uni_robot_agent.integrations.prepared_episode import Episode
    from uni_robot_agent.tools.gripper.provider import GripperTools
    from LivinPolicyLab.policy.OpenRUA.navigation_tools import NavigationTools

ROOT = Path(__file__).resolve().parents[1]


class TransportFixture:
    def __init__(self, ik):
        self.robot = ik.robot
        self.q = self.robot.clip_configuration(self.robot.q_zero.copy())
        for side in ('left', 'right'):
            self.q[self.robot.dof_index(side + '_elbow_joint')] = 1.
        self.steps, self.ended, self.actions = 0, False, []
        self.height = .74

    def observe(self):
        r = self.robot
        r.cache_forward_kinematics(self.q, auto_clip=False)
        wrists = {}
        for side in ('left', 'right'):
            pose = r.frame_placement(side + '_wrist_yaw_link')
            wrists[side] = dict(position=pose.translation.tolist(),
                                quaternion=Rotation.from_matrix(pose.rotation).as_quat(scalar_first=True).tolist())
        model = r.pinocchio_wrapper.model
        return dict(instruction='Close the door, then pass through.', ended=self.ended,
                    state={'g1': dict(joint_names=r.joint_names, joint_positions=self.q.tolist(),
                        joint_limits=np.c_[model.lowerPositionLimit, model.upperPositionLimit].tolist(),
                        root_pose=dict(position=[0., 0., 0.], quaternion=[1., 0., 0., 0.]),
                        wrists=wrists, episode_from_base=np.eye(4).tolist(),
                        control_steps=self.steps, control_dt=.02, control_budget=1000,
                        base_height_command=self.height, base_height_bounds=[.55,.74])},
                    vision={'front': dict(color=np.full((16, 16, 3), [220, 30, 10], dtype=np.uint8),
                        depth=np.ones((16, 16), dtype=np.float32), intrinsic_matrix=np.eye(3), camera_to_base=np.eye(4))})

    def act(self, action):
        self.actions.append(deepcopy(action))
        if 'joint_targets' in action:
            for name, value in action['joint_targets'].items():
                self.q[self.robot.dof_index(name)] = value
            self.steps += action['steps']
        elif 'base_height' in action:
            self.height = action['base_height']
            self.steps += action['steps']
        elif action['stop']:
            self.ended = True
        else:
            self.steps += 10
        return self.observe()


@unittest.skipUnless(NATIVE, "Run with the OpenRUA environment for native RUA/IK checks")
class NativeBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ik = G1IK(ROOT.parent / 'third_party/groot_wbc')

    def setUp(self):
        self.transport = TransportFixture(self.ik)
        self.backend = G1Backend(self.transport, self.ik, 'test')

    def test_native_ik_holds_measured_pose_with_lower_joints_locked(self):
        g1 = self.backend.g1
        measured = dict(zip(g1['joint_names'], g1['joint_positions']))
        result = self.ik.solve(g1, g1['wrists'])
        self.assertEqual(set(result), set(ARM_NAMES['left'] + ARM_NAMES['right']))
        self.assertLess(max(abs(result[n] - measured[n]) for n in result), .001)
        target = deepcopy(g1['wrists'])
        target['left']['position'][0] += .03
        moved = self.ik.solve(g1, target)
        self.assertGreater(np.linalg.norm([moved[n] - result[n] for n in result]), .01)

    def test_height_command_is_a_native_policy_input_not_joint_or_root_target(self):
        from uni_robot_agent.services.environment.contracts import NativeCommand, RequestRejected
        before = self.transport.q.copy()
        self.backend.step_native(NativeCommand(values=[.64]))
        self.assertEqual(self.transport.actions[-1], {'base_height': .64, 'steps': 5})
        np.testing.assert_array_equal(self.transport.q, before)
        self.assertEqual(self.backend.g1['base_height_command'], .64)
        for bad in [.54, .75]:
            with self.assertRaises(RequestRejected):
                self.backend.step_native(NativeCommand(values=[bad]))

    def test_partial_navigation_returns_current_state_and_can_capture_then_recover(self):
        from unittest.mock import Mock
        from uni_robot_agent.services.environment.contracts import NativeCommand
        original = self.transport.act
        def partial(action):
            obs = original(action)
            obs['state']['g1']['navigation_feedback'] = dict(status='partial',
                stop_reason='observation_boundary', executed_control_steps=10)
            obs['vision']['front']['color'][:] = [30, 220, 10]
            return obs
        self.transport.act = partial
        receipt = self.backend.step_native(NativeCommand(values=[1., 0., 0.]))
        self.assertFalse(receipt.state.ended)
        self.assertEqual(receipt.state.native_steps, 10)
        self.assertEqual(receipt.state.metadata['navigation']['status'], 'partial')
        self.assertEqual(self.backend.capture().state_version, self.backend.version)
        ep = Mock()
        ep.state = receipt.state
        ep.publish.return_value = SimpleNamespace(state_after=receipt.state, feedback={})
        result = NavigationTools(ep).navigate([[1., 0., 0.]])
        self.assertFalse(result.action.complete)
        self.assertEqual(result.extra['navigation']['status'], 'partial')
        self.transport.act = original
        recovered = self.backend.step_native(NativeCommand(values=[-.2, 0., 0.]))
        self.assertEqual(recovered.state.native_steps, 20)
        self.assertFalse(recovered.state.ended)

    def test_failed_execution_does_not_expose_cached_state_as_current(self):
        from unittest.mock import Mock
        from uni_robot_agent.services.environment.contracts import NativeCommand, RequestRejected
        self.transport.act = Mock(side_effect=RuntimeError('connection lost after motion'))
        with self.assertRaisesRegex(RuntimeError, 'connection lost'):
            self.backend.step_native(NativeCommand(values=[1., 0., 0.]))
        with self.assertRaisesRegex(RequestRejected, 'historical'):
            self.backend.read_state()
        with self.assertRaisesRegex(RequestRejected, 'historical'):
            self.backend.capture()

    def test_cleanup_does_not_submit_stop(self):
        self.backend.finish('server_shutdown')
        self.assertEqual(self.transport.actions, [])
        self.backend.finish('completion_claimed', 'success')
        self.assertEqual(self.transport.actions, [dict(trajectory=[], stop=True)])
        self.assertIsNone(self.backend.finish('session_finished')['task_success'])

    def test_bridge_runs_actions_on_owner_thread_and_preserves_rgb(self):
        from LivinPolicyLab.policy.OpenRUA.bridge import Bridge, Transport
        owner = threading.get_ident()
        fixture = self.transport
        calls, outputs, failures = [], [], []

        class Environment:
            def get_obs(self):
                self.assert_owner()
                return fixture.observe()
            def is_episode_end(self):
                self.assert_owner()
                return fixture.ended
            def assert_owner(self):
                if threading.get_ident() != owner:
                    raise AssertionError('Simulator accessed from the HTTP thread')
            def take_action(self, action):
                self.assert_owner()
                calls.append(action)
                fixture.act(action)

        with tempfile.TemporaryDirectory() as tmp:
            bridge = Bridge(Environment(), Path(tmp) / 'actions.jsonl')
            transport = Transport(bridge.start())
            def worker():
                try:
                    outputs.append(transport.observe())
                    outputs.append(transport.act({'trajectory': [], 'stop': True}))
                except Exception as exc:
                    failures.append(exc)
            thread = threading.Thread(target=worker)
            thread.start()
            try:
                bridge.serve(SimpleNamespace(poll=lambda: None if thread.is_alive() else 0), 10)
            finally:
                bridge.close()
                thread.join(timeout=2)
            self.assertFalse(thread.is_alive())
            self.assertEqual(failures, [])
            self.assertEqual(calls, [{'trajectory': [], 'stop': True}])
            self.assertTrue(outputs[-1]['ended'])
            pixel = outputs[0]['vision']['front']['color'][0, 0]
            self.assertGreater(int(pixel[0]) - int(pixel[2]), 190)

    def test_native_http_tools_and_stale_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            info = EpisodeInfo(episode_id='test', integration='livin_g1', task='Test', environment=self.backend.description)
            service = EnvironmentService(self.backend, info, ArtifactStore(Path(tmp) / 'server'))
            service.initialize()
            host = HttpServer(create_app(build_router(service), on_close=service.close))
            host.start_background()
            client = EnvironmentClient(host.url)
            try:
                info = client.connect()
                episode = Episode(client, info, Path(tmp) / 'episode', artifacts=ArtifactStore(Path(tmp) / 'client'))
                tools = {t.name: t.handler for t in GripperTools(episode).get_tools()}
                output = tools['hold'](steps=2)
                self.assertTrue(output.success, output.error)
                self.assertEqual(episode.state.native_steps, 10)
                before = len(self.transport.actions)
                with self.assertRaises(EnvironmentRequestError):
                    client.step(StepRequest(command=JointCommand(arms={'left': JointTarget(joints=[0.] * 7, gripper=1.)}),
                                            expected_state_version=0))
                self.assertEqual(len(self.transport.actions), before)
                nav = NavigationTools(episode).get_tools()[0].handler(trajectory=[[.5, 0., 0.]])
                self.assertTrue(nav.success, nav.error)
                self.assertEqual(episode.state.native_steps, 20)
                target = deepcopy(self.backend.g1['wrists']['left'])
                target['position'][0] += .03
                pose = target['position'] + Rotation.from_quat(target['quaternion'], scalar_first=True).as_euler('xyz').tolist()
                output = tools['move'](targets=[{'arm': 'left', 'pose': pose}], max_steps=24)
                self.assertTrue(output.success, output.error)
                self.assertLess(np.linalg.norm(np.asarray(self.backend.g1['wrists']['left']['position'])
                                               - target['position']), .01)
                for name in ('grasp', 'release'):
                    output = tools[name](targets=[{'arm': 'left'}, {'arm': 'right'}], steps=10)
                    self.assertTrue(output.success, output.error)
                self.assertGreater(self.backend.read_state().arms['left'].gripper, .9)
                self.assertGreater(self.backend.read_state().arms['right'].gripper, .9)
                frames = self.backend.capture().freeze()
                self.assertGreater(frames.cameras['front'].rgb[0, 0, 0], frames.cameras['front'].rgb[0, 0, 2])
            finally:
                client.close()
                host.stop()


if __name__ == '__main__':
    unittest.main()
