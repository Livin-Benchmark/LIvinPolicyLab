"""Continue a model episode across stage STOPs without clearing native history."""

import unittest

import numpy as np

from LivinPolicyLab.policy.LightNav.model import Model


class Agent:
    def __init__(self):
        self.reset_count = 0
        self.frames = []
        self.instructions = []

    def reset(self, instruction):
        self.reset_count += 1
        self.frames.clear()

    def observe(self, rgb):
        self.frames.append(rgb.copy())

    def predict_waypoints(self, instruction, **kwargs):
        self.instructions.append(instruction)
        return np.zeros((1, 3)), "stop", 0.0


class StageTests(unittest.TestCase):
    def test_continuation_preserves_native_frames_without_resetting_agent(self):
        agent = Agent()
        model = Model(
            {"observation_fields": {"rgb": ["vision", "front", "color"], "instruction": ["instruction"]}}, agent=agent
        )
        obs = {"instruction": "First", "vision": {"front": {"color": np.zeros((8, 8, 3), np.uint8)}}}
        model.update_obs(obs)
        self.assertTrue(model.get_action()["stop"])
        resets = agent.reset_count
        model.advance_stage({"instruction": "Second", "stage_index": 1})
        obs["instruction"] = "Second"
        model.update_obs(obs)
        self.assertTrue(model.get_action()["stop"])
        self.assertEqual(agent.reset_count, resets)
        self.assertEqual(len(agent.frames), 2)
        self.assertEqual(agent.instructions, ["First", "Second"])
