"""Check the arguments delivered by launchers without loading model weights."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class LauncherPathsTests(unittest.TestCase):
    def launch(self, policy, variables):
        with tempfile.TemporaryDirectory() as directory:
            env_dir = Path(directory) / 'environment with spaces'
            (env_dir / 'bin').mkdir(parents=True)
            python = env_dir / 'bin/python'
            python.write_text(
                f'#!{sys.executable}\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n'
            )
            python.chmod(0o755)
            prefix = {'InternVLAN1NavDP': 'INTERNVLA', 'NavDP': 'NAVDP',
                      'XNavDP': 'XNAVDP'}[policy]
            environment = {key: value for key, value in os.environ.items()
                           if not key.startswith(('INTERNVLA_', 'NAVDP_', 'XNAVDP_'))}
            environment.update(variables)
            environment[prefix + '_ENV'] = str(env_dir)
            result = subprocess.run(
                ['bash', str(ROOT / 'policy' / policy / 'setup_eval_policy_server.sh'), 'port=23456'],
                cwd=directory, env=environment, check=True, capture_output=True, text=True,
            )
            return json.loads(result.stdout)

    def test_repo_override_reaches_pointnav_runtime(self):
        for policy, prefix, suffix in [('NavDP', 'NAVDP', 'baselines/navdp'),
                                       ('XNavDP', 'XNAVDP', 'baselines/x-navdp/eval/src')]:
            with self.subTest(policy=policy):
                args = self.launch(policy, {prefix + '_REPO': '/custom source',
                                            prefix + '_ASSETS': '/custom weights/model.ckpt'})
                self.assertIn('source_path=/custom source/' + suffix, args)
                self.assertIn('model_path=/custom weights/model.ckpt', args)
                self.assertEqual(args[-1], 'port=23456')
                args = self.launch(policy, {prefix + '_REPO': '/unused',
                                            prefix + '_SOURCE': '/explicit inference'})
                self.assertIn('source_path=/explicit inference', args)

    def test_internvla_paths_are_independent_of_standalone_navdp(self):
        args = self.launch('InternVLAN1NavDP', {
            'INTERNVLA_SOURCE': '/joint source', 'INTERNVLA_ASSETS': '/joint assets',
            'NAVDP_SOURCE': '/standalone source', 'NAVDP_ASSETS': '/standalone.ckpt',
            'NAVDP_ENV': '/wrong environment',
        })
        self.assertIn('source_path=/joint source', args)
        self.assertIn('model_path=/joint assets/checkpoint', args)
        self.assertIn('backbone_path=/joint assets/backbone/depth_anything_v2_vits.pth', args)
        self.assertEqual(args[-1], 'port=23456')
