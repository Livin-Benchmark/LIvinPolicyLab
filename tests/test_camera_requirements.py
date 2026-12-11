"""Camera declarations travel through the real handshake before any model call."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from client_server.ws.model_client import WsModelClient
from client_server.ws.model_server import PolicyServer, PolicyServerConfig


class ServerEntrypointTests(unittest.TestCase):
    def test_tcp_startup_failure_propagates_and_cleans_up(self):
        import setup_policy_server

        server = Mock()
        server.start.side_effect = OSError('Address already in use')
        with patch.object(setup_policy_server, 'ModelServer', return_value=server), \
             patch.object(setup_policy_server.importlib, 'import_module',
                          return_value=SimpleNamespace(Model=Mock())):
            with self.assertRaisesRegex(OSError, 'Address already in use'):
                setup_policy_server.main(dict(policy_name='Fixture', protocol='legacy_tcp', port=19000))
        server.stop.assert_called_once_with()

    def test_both_launchers_advertise_deploy_identity_and_cameras(self):
        from client_server.ws import model_server
        import setup_policy_server

        config = dict(policy_name='InternVLAN1NavDP', protocol='ws', port=19000, seed=23, cameras=['front', 'down'],
                      observations={'cameras': {'front': {'fields': ['color']},
                                                'down': {'fields': ['depth'], 'depth': {'max_depth': 3}}}})
        config.pop('cameras')
        for launcher in ('setup_policy_server', 'ws_module'):
            with self.subTest(launcher=launcher), TemporaryDirectory() as folder:
                path = Path(folder) / 'deploy.json'
                path.write_text(json.dumps(config))
                server = Mock(serve_forever=AsyncMock())
                model = Mock()
                with patch.object(model_server, 'PolicyServer', return_value=server) as factory:
                    if launcher == 'setup_policy_server':
                        with patch.object(setup_policy_server.importlib, 'import_module',
                                          return_value=SimpleNamespace(Model=model)):
                            setup_policy_server.main(config)
                    else:
                        with patch('sys.argv', ['server', '--config-path', str(path)]), \
                             patch.object(model_server.importlib, 'import_module',
                                          return_value=SimpleNamespace(Model=model)):
                            model_server.main()
                model.assert_called_once_with(config)
                self.assertEqual(factory.call_args.args[1].policy_name, 'InternVLAN1NavDP')
                self.assertEqual(factory.call_args.args[1].seed, 23)
                views = factory.call_args.args[1].observations['cameras']
                self.assertEqual(views['front']['fields'], ['color'])
                self.assertEqual(views['down']['depth']['max_depth'], 3)


class CameraRequirementsTests(unittest.IsolatedAsyncioTestCase):
    async def test_sync_client_receives_declared_names_without_model_calls(self):
        names = ['front', 'right', 'back', 'left', 'down']
        # This model has no methods: handshake must not run inference or reset.
        server = PolicyServer(object(), PolicyServerConfig(host='127.0.0.1', port=0, cameras=names,
                                                         camera_fields=['depth', 'intrinsic_matrix'],
                                                         policy_name='OmniNav'))
        await server.start()
        self.addAsyncCleanup(server.stop)

        def connect():
            with WsModelClient(url=server.url, evaluation_id='camera-test', trial_id='episode',
                               max_connect_attempts=1, connect_timeout_s=2, handshake_timeout_s=2) as client:
                return client.server_info

        info = await asyncio.to_thread(connect)
        self.assertEqual(info['cameras'], names)
        self.assertEqual(info['camera_fields'], ['depth', 'intrinsic_matrix'])
        self.assertEqual(info['policy_name'], 'OmniNav')
        self.assertTrue(info['server_instance_id'])

    async def test_per_camera_requirements_round_trip_without_model_calls(self):
        declaration = {"cameras": {
            "front": {"fields": ["color"]},
            "down": {"fields": ["depth", "intrinsic_matrix"],
                     "depth": {"min_depth": .2, "max_depth": 3, "normalize_depth": True}},
        }}
        server = PolicyServer(object(), PolicyServerConfig(host='127.0.0.1', port=0,
                                                         observations=declaration))
        await server.start()
        self.addAsyncCleanup(server.stop)

        def connect():
            with WsModelClient(url=server.url, evaluation_id='views', trial_id='episode',
                               max_connect_attempts=1) as client:
                return client.server_info

        info = await asyncio.to_thread(connect)
        self.assertNotIn('cameras', info)
        self.assertNotIn('camera_fields', info)
        views = info['observations']['cameras']
        self.assertEqual(views['front'], {'fields': ['color']})
        self.assertEqual(views['down']['fields'], ['depth', 'intrinsic_matrix'])
        self.assertEqual(views['down']['depth'], dict(min_depth=.2, max_depth=3.,
                                                     normalize_depth=True, out_of_range='clip'))
        self.assertNotIn('out_of_range', declaration['cameras']['down']['depth'])

    def test_invalid_and_conflicting_observations_are_rejected(self):
        declarations = [[], {}, {'cameras': {}}, {'cameras': []},
                        {'cameras': {'../front': {'fields': ['color']}}},
                        {'cameras': {'front': {'fields': ['depth'], 'deph': {}}}},
                        {'cameras': {'front': {'fields': ['color'], 'depth': {}}}},
                        {'cameras': {'front': {'fields': ['intrinsic_matrix']}}}]
        for fields in ([], 'color', ['color', 'color'], [None], ['extrinsic_matrix'], [{}]):
            declarations.append({'cameras': {'front': {'fields': fields}}})
        for depth in ({'max_depth': 0}, {'min_depth': -1}, {'max_depth': float('inf')},
                      {'normalize_depth': 'false'}, {'out_of_range': 'discard'}, {'max_dept': 3}):
            declarations.append({'cameras': {'front': {'fields': ['depth'], 'depth': depth}}})
        for declaration in declarations:
            with self.subTest(declaration=declaration), self.assertRaises(ValueError):
                PolicyServerConfig(observations=declaration)
        for legacy in ({'cameras': ['front']}, {'camera_fields': []}):
            with self.assertRaisesRegex(ValueError, 'not both'):
                PolicyServerConfig(observations={'cameras': {'front': {'fields': ['color']}}}, **legacy)

    async def test_legacy_server_does_not_invent_camera_requirements(self):
        server = PolicyServer(object(), PolicyServerConfig(host='127.0.0.1', port=0))
        await server.start()
        self.addAsyncCleanup(server.stop)

        def connect():
            with WsModelClient(url=server.url, evaluation_id='legacy', trial_id='episode',
                               max_connect_attempts=1) as client:
                return client.server_info

        info = await asyncio.to_thread(connect)
        self.assertNotIn('cameras', info)
        self.assertNotIn('camera_fields', info)
        self.assertNotIn('policy_name', info)

    def test_invalid_declarations_are_rejected(self):
        for names in ([], ['front', 'front'], 'front', [None], ['../front']):
            with self.subTest(names=names), self.assertRaises(ValueError):
                PolicyServerConfig(cameras=names)

    def test_invalid_camera_fields_are_rejected(self):
        for fields in ('depth', ['depth', 'depth'], [None], ['../depth']):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                PolicyServerConfig(camera_fields=fields)

    def test_invalid_policy_names_are_rejected(self):
        for name in ('', '../LightNav', 'LightNav.model', 4):
            with self.subTest(name=name), self.assertRaises(ValueError):
                PolicyServerConfig(policy_name=name)
