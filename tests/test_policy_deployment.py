"""Exercise real eval shell/process orchestration with a tiny RPC model."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest

ROOT = Path(__file__).resolve().parents[1]


class DeploymentChecks:
    second_episode_marker = '"episode": 1'

    def test_smoke_and_client_failure_clean_up_owned_server(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bin_dir = root / 'env/bin'
            bin_dir.mkdir(parents=True)
            server = root / 'server.py'
            server.write_text(textwrap.dedent('''\
                import asyncio, os, sys
                from pathlib import Path
                sys.path.insert(0, os.getcwd())
                from client_server.ws.model_server import PolicyServer, PolicyServerConfig
                from setup_policy_server import parse_args_and_config
                class Model:
                    def reset(self): pass
                    def update_obs(self, obs): pass
                    def get_action(self):
                        return {'trajectory': [[0.25, 0.0, 0.0]], 'stop': False}
                cfg = parse_args_and_config()
                Path(os.environ['TEST_SERVER_PID']).write_text(str(os.getpid()))
                asyncio.run(PolicyServer(Model(), PolicyServerConfig(
                    host=cfg['host'], port=int(cfg['port'])
                )).serve_forever())
            '''))
            proxy = bin_dir / 'python'
            proxy.write_text(textwrap.dedent(f'''\
                #!{sys.executable}
                import os, sys
                args = sys.argv[1:]
                if args and args[0] == 'setup_policy_server.py':
                    args[0] = {str(server)!r}
                os.execv({sys.executable!r}, [{sys.executable!r}, *args])
            '''))
            proxy.chmod(0o755)
            for args, expected in ((['--smoke'], 0), (['--', sys.executable, '-c', 'raise SystemExit(7)'], 7)):
                with self.subTest(args=args):
                    pid_file = root / 'server.pid'
                    pid_file.unlink(missing_ok=True)
                    env = dict(os.environ, TEST_SERVER_PID=str(pid_file))
                    env.update({self.env_prefix + '_ENV': str(root / 'env'),
                                self.env_prefix + '_LOG_DIR': str(root / 'logs'),
                                self.env_prefix + '_START_TIMEOUT': '10'})
                    result = subprocess.run(['bash', f'policy/{self.policy_name}/eval.sh', *args],
                                            cwd=ROOT, env=env, capture_output=True, text=True, timeout=30)
                    self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
                    self.assertTrue(pid_file.exists(), result.stdout + result.stderr)
                    with self.assertRaises(ProcessLookupError):
                        os.kill(int(pid_file.read_text()), 0)
                    if expected == 0:
                        self.assertIn('SYNTHETIC SMOKE ONLY', result.stdout)
                        self.assertIn(self.second_episode_marker, result.stdout)

    def test_missing_benchmark_command_is_an_error(self):
        result = subprocess.run(['bash', f'policy/{self.policy_name}/eval.sh', '--'], cwd=ROOT,
                                capture_output=True, text=True, timeout=5)
        self.assertEqual(result.returncode, 2)
        self.assertIn('required', result.stderr)


class UniNaVidDeploymentTests(DeploymentChecks, unittest.TestCase):
    policy_name = 'UniNaVid'
    env_prefix = 'UNINAVID'


class JanusBaseDeploymentTests(DeploymentChecks, unittest.TestCase):
    policy_name = 'JanusVLN'
    env_prefix = 'JANUSVLN'

class JanusExtraDeploymentTests(DeploymentChecks, unittest.TestCase):
    policy_name = 'JanusVLN'
    env_prefix = 'JANUSVLN'

    def setUp(self):
        from unittest.mock import patch
        self.override = patch.dict('os.environ', {'JANUSVLN_VARIANT': 'extra'})
        self.override.start()
        self.addCleanup(self.override.stop)


class InternVLADeploymentTests(DeploymentChecks, unittest.TestCase):
    policy_name = 'InternVLAN1NavDP'
    env_prefix = 'INTERNVLA'
    second_episode_marker = '"trial": "episode-2"'


if __name__ == '__main__':
    unittest.main()
