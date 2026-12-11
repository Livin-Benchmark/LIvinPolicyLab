"""Pinned upstream Skills and physical execution feedback, without a model API."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from LivinPolicyLab.policy.SuperNav.native_skills import prepare_snapshot, SkillReader, SKILLS
from LivinPolicyLab.policy.SuperNav.bridge import LivinBridge
from LivinPolicyLab.tests.test_supernav_bridge import Environment, make_bridge


class NativeSkillsTests(unittest.TestCase):
    def test_resume_preserves_sandbox_provider_and_session(self):
        from LivinPolicyLab.policy.SuperNav.continuation import resume_arguments
        args = ['--ask-for-approval', 'never', 'exec', '--json', '-C', '/project',
                '--sandbox', 'read-only', '--model', 'model', '-c', 'model_provider="relay"', 'next stage']
        result = resume_arguments(args, 'same-session')
        self.assertIn('resume', result)
        self.assertNotIn('/project', result)
        self.assertIn('sandbox_mode="read-only"', result)
        self.assertIn('model_provider="relay"', result)
        self.assertEqual(result[-2:], ['same-session', 'next stage'])
        self.assertEqual(resume_arguments(['--version'], 'same-session'), ['--version'])

    def test_native_runner_resumes_only_after_intermediate_stop(self):
        from supernav.runtime.agents import AgentResult
        from LivinPolicyLab.policy.SuperNav.continuation import run_stage_session
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            run = root / 'agent'
            calls = []
            class Agent:
                def run(self, **kwargs):
                    calls.append(kwargs)
                    folder = kwargs['run_dir']
                    (folder/'raw.jsonl').write_text('{}\n')
                    (root/'stage_continuation.json').write_text(__import__('json').dumps(
                        dict(generation=1, terminal=len(calls)>1, instruction='next target')))
                    return AgentResult(0, .1, [], folder/'raw.jsonl', folder/'stderr.log', 'same-session')
            result = run_stage_session(Agent(), prompt='first target', run_dir=run, project_dir=root,
                                       agent_cfg={'command': 'codex'}, model_cfg={}, timeout_s=30)
            self.assertEqual(len(calls), 2)
            self.assertIn('next target', calls[1]['prompt'])
            self.assertIn('same-session', Path(calls[1]['agent_cfg']['command']).read_text())
            self.assertEqual(result.session_id, 'same-session')
            self.assertEqual((run/'raw.jsonl').read_text(), '{}\n{}\n')

    def test_timeout_preserves_partial_turn_logs(self):
        from subprocess import TimeoutExpired
        from LivinPolicyLab.policy.SuperNav.continuation import run_stage_session
        names = ('raw.jsonl', 'stderr.log', 'codex_session.jsonl')
        class Agent:
            def run(self, *, run_dir, **kwargs):
                for name in names:
                    (run_dir/name).write_bytes(name.encode())
                raise TimeoutExpired('codex', 1)
        with tempfile.TemporaryDirectory() as root:
            run = Path(root)/'agent'
            with self.assertRaises(TimeoutExpired):
                run_stage_session(Agent(), prompt='go', run_dir=run, project_dir=Path(root),
                                  agent_cfg={}, model_cfg={}, timeout_s=1)
            for name in names:
                self.assertEqual((run/name).read_bytes(), name.encode())

    def test_verbatim_bundle_gate_and_path_boundary(self):
        source = Path(__file__).resolve().parents[1] / '.model-sources/SuperNav'
        with tempfile.TemporaryDirectory() as root:
            snapshot = prepare_snapshot(source, root)
            reader = SkillReader(snapshot.snapshot_root, Path(root) / 'reads.jsonl')
            with self.assertRaises(ValueError):
                reader.require(0)
            for path, text in reader.allowed.items():
                self.assertEqual(text, (source / 'skills' / path).read_text())
                self.assertEqual(reader.read(path), text)
            reader.require(0)
            reader.require(1)
            for bad in ('../../task.json', '/etc/passwd', SKILLS[0] + '/../SKILL.md'):
                with self.assertRaises(ValueError):
                    reader.read(bad)


    def test_native_init_once_close_outcome(self):
        env = Environment()
        bridge = make_bridge(self, env)
        self.addCleanup(bridge.close)
        self.assertEqual(bridge.handle('GET', '/observation', None)[0], 200)
        self.assertEqual(bridge.handle('GET', '/observation', None)[0], 400)
        self.assertEqual(bridge.handle('POST', '/stop', {'outcome': 'completed'})[0], 400)
        status, result = bridge.handle('POST', '/stop', {'outcome': 'blocked', 'reason': 'No safe opening'})
        self.assertEqual(status, 200)
        self.assertTrue(result['closed'])
        self.assertTrue(result['terminal'])
        self.assertEqual(result['outcome'], 'blocked')


    def test_stage_close_preserves_episode_and_reinitializes_next_stage(self):
        class Stages(Environment):
            def is_episode_end(self):
                return len(self.actions) >= 2

            def get_obs(self):
                obs = super().get_obs()
                obs['instruction'] = 'stage ' + str(len(self.actions))
                return obs

            def take_action(self, action):
                super().take_action(action)
                return dict(event='stage_complete', stage_index=0) if len(self.actions) == 1 else dict(event='stop_complete')

        env = Stages()
        bridge = make_bridge(self, env)
        self.addCleanup(bridge.close)
        bridge.handle('GET', '/observation', None)
        _, closed = bridge.handle('POST', '/stop', {'outcome': 'achieved'})
        self.assertTrue(closed['closed'])
        self.assertFalse(closed['terminal'])
        self.assertEqual(closed['instruction'], 'stage 1')
        old = {'connection_id': 'first'}
        resumed = {'connection_id': 'second'}
        self.assertEqual(bridge.handle('GET', '/observation', old)[0], 200)
        self.assertEqual(bridge.handle('GET', '/observation', old)[0], 400)
        status, observation = bridge.handle('GET', '/observation', resumed)
        self.assertEqual(status, 200)
        self.assertEqual(observation['instruction'], 'stage 1')
        self.assertEqual(bridge.handle('GET', '/observation', resumed)[0], 400)
        self.assertEqual(len(env.actions), 1)
        _, final = bridge.handle('POST', '/stop', {'outcome': 'achieved'})
        self.assertTrue(final['closed'])
        self.assertTrue(final['terminal'])
