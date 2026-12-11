"""SuperNav tool-bridge checks with a controlled environment; not navigation results."""
import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

import numpy as np

from LivinPolicyLab.policy.SuperNav.bridge import LivinBridge
from LivinPolicyLab.policy.SuperNav.model import Model

VIEWS = ('front', 'right', 'back', 'left')


class Environment:
    """Mimics the benchmark's observation-origin rule and immediate STOP."""

    def __init__(self, limit=None):
        self.actions = []
        self.origin_ready = False
        self.limit = limit
        self.thread = None

    def is_episode_end(self):
        return bool(self.actions and self.actions[-1]['stop']) or (
            self.limit is not None and len(self.actions) >= self.limit)

    def get_obs(self):
        self.thread = threading.current_thread()
        self.origin_ready = True
        rgb = np.full((48, 64, 3), len(self.actions), dtype=np.uint8)
        return dict(instruction='walk to the sink', vision={view: dict(color=rgb) for view in VIEWS})

    def take_action(self, action):
        if threading.current_thread() is not self.thread:
            raise AssertionError('simulator touched from another thread')
        if not self.origin_ready:
            raise AssertionError('action without an observation-time origin')
        self.origin_ready = False
        self.actions.append(action)
        return dict(event='stop_complete' if action['stop'] else 'segment_complete')


def call(port, route, payload=None):
    request = urllib.request.Request(
        f'http://127.0.0.1:{port}{route}', data=None if payload is None else json.dumps(payload).encode(),
        headers={'Content-Type': 'application/json'})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=10) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def make_bridge(test, env, **options):
    directory = tempfile.TemporaryDirectory()
    test.addCleanup(directory.cleanup)
    options.setdefault('trace_path', Path(directory.name) / 'trace.jsonl')
    return LivinBridge(env, native_geometry_source=Path(__file__).resolve().parents[1] / '.model-sources/SuperNav',
                       geometry={}, **options)


class BridgeTests(unittest.TestCase):
    def run_agent(self, env, script, **options):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        trace = Path(directory.name) / 'trace.jsonl'
        bridge = make_bridge(self, env, trace_path=trace, **options)
        self.addCleanup(bridge.close)
        env.get_obs()  # deploy reads the instruction before starting the agent
        port = bridge.start()
        replies = []
        agent = threading.Thread(target=lambda: replies.extend(call(port, *step) for step in script))
        agent.start()
        bridge.serve(agent.is_alive)
        agent.join()
        return bridge, replies, [json.loads(line) for line in trace.read_text().splitlines()]


    def test_unsupported_tools_are_rejected(self):
        env = Environment()
        _, replies, _ = self.run_agent(env, [
            ('/observation',), ('/step', {'action': 'forward'}), ('/visual_point', {}), ('/turn', {}), ('/navigate', {}), ('/claim', {})])
        self.assertEqual([status for status, _ in replies], [200, 400, 400, 400, 400, 400])
        self.assertEqual(env.actions, [])



    def test_simulator_error_unblocks_http_caller_and_propagates(self):
        class BrokenEnvironment(Environment):
            def get_obs(self):
                raise RuntimeError('sensor failed')

        bridge = make_bridge(self, BrokenEnvironment())
        self.addCleanup(bridge.close)
        port = bridge.start()
        replies = []
        client = threading.Thread(target=lambda: replies.append(call(port, '/observation')))
        client.start()
        with self.assertRaisesRegex(RuntimeError, 'sensor failed'):
            bridge.serve(client.is_alive)
        client.join(timeout=2)
        self.assertFalse(client.is_alive())
        self.assertEqual(replies[0][0], 500)
        self.assertTrue(replies[0][1]['terminal'])

    def test_stub_model_never_acts(self):
        from LivinPolicyLab.policy.SuperNav.deploy import load_config
        model = Model(load_config()[1])
        model.reset()
        with self.assertRaises(RuntimeError):
            model.get_action()


if __name__ == '__main__':
    unittest.main()

class StageBridgeTests(unittest.TestCase):
    run_agent = BridgeTests.run_agent

    def test_intermediate_stop_returns_next_instruction_and_keeps_agent_session(self):
        class StagedEnvironment(Environment):
            def is_episode_end(self):
                return sum(bool(action['stop']) for action in self.actions) >= 2

            def get_obs(self):
                obs = super().get_obs()
                obs['instruction'] = 'First' if not self.actions else 'Second'
                return obs

            def take_action(self, action):
                result = super().take_action(action)
                if action['stop'] and not self.is_episode_end():
                    return dict(event='stage_complete', stage_index=1)
                return result

        env = StagedEnvironment()
        bridge, replies, _ = self.run_agent(env, [('/observation',), ('/stop', {}), ('/observation',), ('/stop', {})])
        self.assertFalse(replies[1][1]['terminal'])
        self.assertEqual(replies[1][1]['instruction'], 'Second')
        self.assertTrue(replies[3][1]['terminal'])
        self.assertEqual(len(env.actions), 2)

class NativeExecutionThreadTests(unittest.TestCase):
    run_agent = BridgeTests.run_agent
    def test_native_turn_executes_only_on_simulator_thread(self):
        from unittest.mock import patch
        def turn(bridge, body, source):
            return bridge.execute([[0., 0., .5]])
        env = Environment()
        with patch('LivinPolicyLab.policy.SuperNav.native_geometry.turn', side_effect=turn):
            bridge, replies, trace = self.run_agent(env, [
                ('/observation',), ('/native_turn', {'action': 'turn_left'}),
                ('/stop', {'outcome': 'blocked'}), ('/native_turn', {})])
        self.assertEqual([status for status, _ in replies], [200, 200, 200, 400])
        self.assertEqual(env.actions[0], {'trajectory': [[0., 0., .5]], 'stop': False})
        self.assertEqual(bridge.summary()['actions'], 1)
        self.assertNotEqual(replies[0][1]['observation_id'], replies[1][1]['observation_id'])
        self.assertTrue(all('images' not in row['result'] for row in trace))
