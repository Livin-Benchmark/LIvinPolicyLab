"""Deployment loop checks; controlled environments do not prove navigation."""
import asyncio
import importlib
import json
import subprocess
import sys
import unittest

import numpy as np

from client_server.ws.model_client import WsModelClient
from client_server.ws.model_server import PolicyServer, PolicyServerConfig
from LivinPolicyLab.utils.navigation_deploy import eval_one_episode
from LivinPolicyLab.utils.process_data import encode_image_bit


POLICIES = ('UniNaVid', 'LightNav', 'JanusVLN', 'InternVLAN1NavDP',
            'OmniNav', 'OmniNavPointNav', 'NavDP', 'XNavDP')
PATH = {'trajectory': [[i * .1, i * .02, .1 if i else 0.] for i in range(7)], 'stop': False}
STOP = {'trajectory': [], 'stop': True}


class Environment:
    def __init__(self, limit=10):
        self.actions = []
        self.limit = limit

    def is_episode_end(self):
        return len(self.actions) >= self.limit or bool(self.actions and self.actions[-1]['stop'])

    def get_obs(self):
        # The pixel identifies completed executions, not predicted waypoints.
        rgb = np.full((8, 8, 3), len(self.actions) + 20, np.uint8)
        return {'instruction': 'go', 'vision': {'front': {'color': encode_image_bit(rgb)}}}

    def take_action(self, result):
        self.actions.append(result)


class Client:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.calls = []

    def call(self, func_name, obs=None):
        self.calls.append(func_name)
        if func_name == 'get_action':
            return next(self.outputs)


class DeployTests(unittest.TestCase):
    def test_all_entrypoints_preserve_segments_and_forward_stop(self):
        for name in POLICIES:
            with self.subTest(policy=name):
                env = Environment()
                client = Client([PATH, PATH, STOP])
                module = importlib.import_module(f'LivinPolicyLab.policy.{name}.deploy')
                module.eval_one_episode(env, client)
                self.assertEqual(env.actions, [PATH, PATH, STOP])
                self.assertEqual(client.calls, ['reset'] + ['update_obs', 'get_action'] * 3)

    def test_imports_need_no_model_or_simulator_packages(self):
        code = '''import importlib, sys
for name in %s:
    importlib.import_module('LivinPolicyLab.policy.' + name + '.deploy')
assert not {'torch', 'transformers', 'habitat', 'isaaclab'} & set(sys.modules)
assert not any(name.endswith(('.model', '.backend')) and '.policy.' in name for name in sys.modules)
''' % json.dumps(POLICIES)
        subprocess.run([sys.executable, '-c', code], check=True)

    def test_environment_termination_stops_requests(self):
        for limit in (0, 1):
            env, client = Environment(limit), Client([PATH])
            eval_one_episode(env, client)
            self.assertEqual(len(env.actions), limit)
            self.assertEqual(client.calls.count('get_action'), limit)

    def test_termination_during_inference_prevents_execution(self):
        env = Environment()
        class ExpiringClient(Client):
            def call(self, func_name, obs=None):
                result = super().call(func_name, obs)
                if func_name == 'get_action':
                    env.limit = 0
                return result
        eval_one_episode(env, ExpiringClient([PATH]))
        self.assertEqual(env.actions, [])

    def test_bad_responses_raise_before_execution(self):
        for bad in (None, {}, {'trajectory': [], 'stop': False},
                    {'trajectory': [[float('nan'), 0, 0]], 'stop': False},
                    {'trajectory': [[1, 0, 0]], 'stop': True},
                    dict(PATH, frame='base_link')):
            with self.subTest(bad=bad):
                env = Environment()
                with self.assertRaises(ValueError):
                    eval_one_episode(env, Client([bad]))
                self.assertEqual(env.actions, [])

    def test_execution_and_rpc_errors_propagate(self):
        class BrokenEnv(Environment):
            def take_action(self, result):
                raise RuntimeError('unsupported navigation execution')
        client = Client([PATH, STOP])
        with self.assertRaisesRegex(RuntimeError, 'unsupported navigation'):
            eval_one_episode(BrokenEnv(), client)
        self.assertEqual(client.calls, ['reset', 'update_obs', 'get_action'])
        class BrokenClient(Client):
            def call(self, func_name, obs=None):
                if func_name == 'get_action':
                    raise RuntimeError('RPC failed')
        env = Environment()
        with self.assertRaisesRegex(RuntimeError, 'RPC failed'):
            eval_one_episode(env, BrokenClient([]))
        self.assertEqual(env.actions, [])


class WireTests(unittest.IsolatedAsyncioTestCase):
    async def test_encoded_observations_follow_execution_and_reset(self):
        class Policy:
            def __init__(self):
                self.episodes = []
            def reset(self):
                self.episodes.append([])
            def update_obs(self, obs):
                self.episodes[-1].append(int(obs['vision']['front']['color'][0, 0, 0]))
            def get_action(self):
                return PATH if len(self.episodes[-1]) < 3 else STOP
        policy = Policy()
        server = PolicyServer(policy, PolicyServerConfig(host='127.0.0.1', port=0))
        await server.start()
        def run():
            client = WsModelClient(url=server.url, evaluation_id='deploy-test',
                                   trial_id='a', max_connect_attempts=1, request_timeout_s=3)
            try:
                for trial in ('a', 'b'):
                    client.trial_id = trial
                    env = Environment()
                    eval_one_episode(env, client)
                    self.assertEqual(env.actions, [PATH, PATH, STOP])
            finally:
                client.close()
        try:
            await asyncio.to_thread(run)
            self.assertEqual(policy.episodes, [[20, 21, 22], [20, 21, 22]])
        finally:
            await server.stop()
