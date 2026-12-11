"""Adapter boundary checks with model generation replaced, not GPU validation."""

import math
import sys
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np

from client_server.ws.model_server import PolicyServer, PolicyServerConfig
from client_server.ws.protocol.client import PolicyEvalClient, PolicyEvalClientConfig
from client_server.ws.protocol.exceptions import WsError
from LivinPolicyLab.policy.UniNaVid.model import Model as UniNaVid
from LivinPolicyLab.policy.LightNav.model import Model as LightNav
from LivinPolicyLab.utils.process_data import encode_image_bit
from LivinPolicyLab.utils.navigation import (
    ObservationReader,
    first_pose_result,
    navigation_result,
)


FIELDS = {
    "rgb": ["vision", "front", "color"],
    "instruction": ["instruction"],
}


def observation(value=1, instruction="go to the door"):
    return {
        "instruction": instruction,
        "vision": {"front": {"color": np.full((8, 8, 3), value, dtype=np.uint8)}},
        "unused": {"pose": [0, 0, 0]},
    }


class TextBackend:
    def __init__(self, *outputs):
        self.outputs = iter(outputs)
        self.calls = []
        self.reset_count = 0

    def reset(self):
        self.reset_count += 1

    def generate(self, frames, instruction):
        self.calls.append(([int(frame[0, 0, 0]) for frame in frames], instruction))
        return next(self.outputs)


class WaypointAgent:
    def __init__(self, waypoints):
        self.waypoints = waypoints
        self.calls = []
        self.frames = []

    def reset(self, instruction):
        self.frames = []

    def observe(self, rgb):
        self.frames.append(rgb)

    def predict_waypoints(self, instruction, task_type):
        self.calls.append((instruction, task_type, len(self.frames)))
        return self.waypoints, "fixture tokens", 0.0


class ObservationTests(unittest.TestCase):
    def test_selects_configured_paths_and_owns_writable_rgb(self):
        reader = ObservationReader(
            {"rgb": ["camera", "rgb"], "instruction": ["task", "text"]}
        )
        source = observation()["vision"]["front"]["color"]
        source.flags.writeable = False
        rgb, instruction = reader.read(
            {"camera": {"rgb": source}, "task": {"text": "turn left"}, "extra": 1}
        )
        rgb[0, 0] = 255
        self.assertEqual(instruction, "turn left")
        self.assertEqual(int(source[0, 0, 0]), 1)

    def test_invalid_fields_and_observations_fail_explicitly(self):
        for fields in ({}, {"rgb": "vision.front", "instruction": ["instruction"]}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                ObservationReader(fields)
        reader = ObservationReader(FIELDS)
        for obs in (
            {},
            observation(instruction=""),
            {"instruction": "go", "vision": {"front": {"color": b"undecoded"}}},
        ):
            with self.subTest(obs=obs), self.assertRaises(ValueError):
                reader.read(obs)


class ResultTests(unittest.TestCase):
    def test_stop_and_geometric_trajectory_are_distinct(self):
        self.assertEqual(
            navigation_result(stop=True),
            {"trajectory": [], "stop": True},
        )
        self.assertEqual(
            navigation_result([[0, 0, math.pi / 6]])["trajectory"],
            [[0.0, 0.0, math.pi / 6]],
        )
        for points in ([], [[1, 2]], [[1, 2, np.nan]]):
            with self.subTest(points=points), self.assertRaises(ValueError):
                navigation_result(points)
        with self.assertRaises(ValueError):
            navigation_result([[0, 0, 0]], stop=True)

    def test_first_pose_preserves_cumulative_geometry_and_lateral(self):
        result = first_pose_result([[0, 0, 0], [0.2, 0.1, -0.3], [0.4, 0.3, -0.5]])
        self.assertEqual(result["trajectory"], [[0.2, 0.1, -0.3]])
        self.assertFalse(result["stop"])
        self.assertTrue(first_pose_result(np.zeros((4, 3)))["stop"])
        for value in ([], [[np.inf, 0, 0]], [1, 2, 3]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                first_pose_result(value)


class UniNaVidTests(unittest.TestCase):
    def test_stop_discards_tail_and_requires_reset(self):
        backend = TextBackend('stop forward', 'right')
        model = UniNaVid({'observation_fields': FIELDS}, backend=backend)
        model.update_obs(observation())
        self.assertTrue(model.get_action()['stop'])
        self.assertFalse(model.pending_actions)
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, 'has stopped'):
                model.update_obs(observation())
            with self.assertRaisesRegex(ValueError, 'has stopped'):
                model.get_action()
        self.assertEqual(len(backend.calls), 1)
        model.reset()
        model.update_obs(observation(instruction='new task'))
        self.assertAlmostEqual(model.get_action()['trajectory'][0][2], -math.pi / 6)

    def test_native_two_action_cadence_keeps_intermediate_frames(self):
        backend = TextBackend("forward left right", "stop")
        model = UniNaVid({"observation_fields": FIELDS}, backend=backend)
        model.update_obs(observation(1))
        self.assertEqual(model.get_action()["trajectory"], [[0.25, 0.0, 0.0]])
        model.update_obs(observation(2))
        turn = model.get_action()
        self.assertAlmostEqual(turn["trajectory"][0][2], math.pi / 6)
        self.assertEqual(len(backend.calls), 1)
        model.update_obs(observation(3))
        self.assertTrue(model.get_action()["stop"])
        self.assertEqual([frames for frames, _ in backend.calls], [[1], [2, 3]])

    def test_reset_discards_pending_actions_frames_and_native_cache(self):
        backend = TextBackend("left right", "forward")
        model = UniNaVid({"observation_fields": FIELDS}, backend=backend)
        model.update_obs(observation(1))
        model.get_action()
        model.update_obs(observation(2))
        model.reset()
        model.update_obs(observation(3, "new task"))
        result = model.get_action()
        self.assertEqual(result["trajectory"], [[0.25, 0.0, 0.0]])
        self.assertEqual(backend.calls[-1], ([3], "new task"))
        self.assertEqual(backend.reset_count, 2)

    def test_invalid_generation_is_error_and_clears_partial_state(self):
        backend = TextBackend("forward unknown", "right")
        model = UniNaVid({"observation_fields": FIELDS}, backend=backend)
        model.update_obs(observation())
        with self.assertRaisesRegex(ValueError, "invalid Uni-NaVid"):
            model.get_action()
        with self.assertRaisesRegex(ValueError, "fresh update_obs"):
            model.get_action()
        model.update_obs(observation(2))
        self.assertAlmostEqual(model.get_action()["trajectory"][0][2], -math.pi / 6)
        self.assertEqual(backend.reset_count, 2)

    def test_requires_new_observation_and_reset_for_changed_instruction(self):
        model = UniNaVid(
            {"observation_fields": FIELDS}, backend=TextBackend("forward left")
        )
        with self.assertRaisesRegex(ValueError, "fresh update_obs"):
            model.get_action()
        model.update_obs(observation())
        model.get_action()
        with self.assertRaisesRegex(ValueError, "fresh update_obs"):
            model.get_action()
        with self.assertRaisesRegex(ValueError, "reset first"):
            model.update_obs(observation(instruction="changed"))

    def test_deployment_constructs_backend_with_full_asset_config(self):
        config = {
            "observation_fields": FIELDS,
            "model_path": "/weights/uninavid",
            "vision_checkpoint": "/weights/eva.pth",
        }
        factory = Mock(return_value=TextBackend("stop"))
        module = types.ModuleType("LivinPolicyLab.policy.UniNaVid.backend")
        module.UniNaVidBackend = factory
        with patch.dict(sys.modules, {module.__name__: module}):
            UniNaVid(config)
        factory.assert_called_once_with(config)

    def test_rejects_invalid_motion_scale(self):
        for value in (0, -1, math.nan, math.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                UniNaVid(
                    {"observation_fields": FIELDS, "forward_step_m": value},
                    backend=TextBackend("stop"),
                )


class LightNavTests(unittest.TestCase):
    def test_uses_vln_prompt_and_reinfers_after_each_observation(self):
        agent = WaypointAgent([[0, 0, 0], [0.2, 0.1, 0.3], [1, 0, 0]])
        model = LightNav({"observation_fields": FIELDS}, agent=agent)
        for idx in (1, 2):
            model.update_obs(observation(idx))
            result = model.get_action()
            self.assertEqual(result["trajectory"], [[0.2, 0.1, 0.3]])
        self.assertEqual(
            agent.calls,
            [("go to the door", "vlnce_traj", 1), ("go to the door", "vlnce_traj", 2)],
        )
        model.reset()
        model.update_obs(observation(3, "new task"))
        model.get_action()
        self.assertEqual(agent.calls[-1], ("new task", "vlnce_traj", 1))

    def test_stop_is_explicit_and_bad_decode_is_not_stop(self):
        agent = WaypointAgent(np.zeros((4, 3)))
        model = LightNav({"observation_fields": FIELDS}, agent=agent)
        model.update_obs(observation())
        self.assertTrue(model.get_action()["stop"])
        with self.assertRaisesRegex(ValueError, 'has stopped'):
            model.update_obs(observation())
        with self.assertRaisesRegex(ValueError, 'has stopped'):
            model.get_action()
        model.reset()
        agent.waypoints = [[np.nan, 0, 0]]
        model.update_obs(observation())
        with self.assertRaisesRegex(ValueError, "finite"):
            model.get_action()
        self.assertEqual(agent.frames, [])
        with self.assertRaisesRegex(ValueError, "fresh update_obs"):
            model.get_action()

    def test_deployment_selects_vln_assets_and_native_options(self):
        agent = WaypointAgent(np.zeros((1, 3)))
        factory = Mock(return_value=agent)
        module = types.ModuleType("lightnav.tracking")
        module.build_tracking_agent = factory
        with patch.dict(
            sys.modules, {"lightnav": types.ModuleType("lightnav"), module.__name__: module}
        ):
            LightNav({
                "observation_fields": FIELDS, "model_path": "/weights/lightnav",
                "backend": "hf", "action_tokenizer_bundle": "/weights/rvq",
            })
        factory.assert_called_once_with(
            "/weights/lightnav", task_key="vlnce", backend="hf",
            action_tokenizer_bundle="/weights/rvq",
        )


class AdapterWireTests(unittest.IsolatedAsyncioTestCase):
    async def test_configured_image_paths_respect_shared_decoder_boundary(self):
        rgb = observation()["vision"]["front"]["color"]
        cases = [
            (["vision", "other_camera", "color"],
             {"vision": {"other_camera": {"color": encode_image_bit(rgb)}}}, False),
            (["camera", "rgb"], {"camera": {"rgb": rgb}}, False),
            (["camera", "rgb"], {"camera": {"rgb": encode_image_bit(rgb)}}, True),
        ]
        for path, obs, expect_error in cases:
            with self.subTest(path=path, expect_error=expect_error):
                model = LightNav(
                    {"observation_fields": {"rgb": path, "instruction": ["task", "text"]}},
                    agent=WaypointAgent([[0.25, 0, 0]]),
                )
                server = PolicyServer(model, PolicyServerConfig(host="127.0.0.1", port=0))
                await server.start()
                self.addAsyncCleanup(server.stop)
                client = PolicyEvalClient(PolicyEvalClientConfig(
                    url=server.url, evaluation_id="image-path-fixture",
                    max_connect_attempts=1, request_timeout_s=2, close_timeout_s=2,
                ))
                self.addAsyncCleanup(client.close)
                await client.connect()
                obs["task"] = {"text": "go forward"}
                if expect_error:
                    with self.assertLogs("client_server.ws.model_server", level="ERROR"):
                        with self.assertRaisesRegex(WsError, "vision camera fields"):
                            await client.infer(obs)
                else:
                    response = await client.infer(obs)
                    self.assertEqual(
                        response.payload["actions"]["trajectory"], [[0.25, 0.0, 0.0]]
                    )
                await client.close()
                await server.stop()

    async def test_both_adapters_serve_one_common_result_over_websocket(self):
        models = [
            UniNaVid({"observation_fields": FIELDS}, backend=TextBackend("forward stop")),
            LightNav({"observation_fields": FIELDS}, agent=WaypointAgent([[0.25, 0, 0]])),
        ]
        for model in models:
            with self.subTest(model=type(model).__module__):
                server = PolicyServer(model, PolicyServerConfig(host="127.0.0.1", port=0))
                await server.start()
                self.addAsyncCleanup(server.stop)
                client = PolicyEvalClient(PolicyEvalClientConfig(
                    url=server.url, evaluation_id="adapter-fixture",
                    max_connect_attempts=1, request_timeout_s=2, close_timeout_s=2,
                ))
                self.addAsyncCleanup(client.close)
                await client.connect()
                await client.reset(trial_id="episode-a")
                obs = observation()
                obs["vision"]["front"]["color"] = encode_image_bit(
                    obs["vision"]["front"]["color"]
                )
                response = await client.infer(obs, trial_id="episode-a")
                self.assertEqual(
                    response.payload["actions"],
                    {"trajectory": [[0.25, 0.0, 0.0]], "stop": False},
                )
                await client.close()
                await server.stop()


if __name__ == "__main__":
    unittest.main()
