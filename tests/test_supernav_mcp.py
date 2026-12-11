"""MCP schemas and actual HTTP forwarding; run in the SuperNav agent environment."""

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import tempfile
from LivinPolicyLab.policy.SuperNav.native_skills import prepare_snapshot, SKILLS
import threading
import unittest

from LivinPolicyLab.policy.SuperNav.livin_mcp import build_server


@unittest.skipUnless(importlib.util.find_spec('mcp'), 'requires SuperNav mcp>=1.27,<2 environment')
class MCPTests(unittest.IsolatedAsyncioTestCase):
    async def test_geometry_schema_and_image_packaging(self):
        calls = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, body):
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps(body).encode())

            def do_GET(self):
                calls.append((self.path, None))
                self.reply(dict(observation_id='obs-0001', view_refs={'front': 'obs-0001:front'},
                                images={'front': base64.b64encode(b'jpeg-test-payload').decode()}))

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                calls.append((self.path, body))
                self.reply(dict(executed=True, terminal=self.path == '/stop'))

        http = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        try:
            directory = tempfile.TemporaryDirectory()
            self.addCleanup(directory.cleanup)
            snapshot = prepare_snapshot(Path(__file__).resolve().parents[1]/'.model-sources/SuperNav', directory.name)
            server = build_server(http.server_port, skill_snapshot=snapshot.snapshot_root)
            tools = {tool.name: tool for tool in await server.list_tools()}
            self.assertEqual(set(tools),
                             {'read_navigation_skill', 'hab_init_scene', 'hab_visual_point_navigate', 'hab_turn', 'hab_close_session'})
            self.assertEqual(tools['hab_visual_point_navigate'].inputSchema['properties']['point']['type'], 'array')
            for skill in SKILLS:
                await server.call_tool('read_navigation_skill', {'path': skill+'/SKILL.md'})
            response = await server.call_tool('hab_init_scene', {})
            content = response[0] if isinstance(response, tuple) else response
            self.assertTrue(any(getattr(item, 'type', None) == 'image' for item in content))
            args = dict(view='front', point=[.5, .9], image_ref='obs-0001:front')
            await server.call_tool('hab_visual_point_navigate', args)
            await server.call_tool('hab_turn', dict(direction='left', degrees=30))
            await server.call_tool('hab_close_session', dict(outcome='blocked', reason='done'))
            self.assertEqual([path for path, _ in calls],
                             ['/observation', '/native_visual_point', '/native_turn', '/stop'])
            self.assertEqual(calls[1][1]['image_ref'], 'obs-0001:front')
            self.assertEqual(calls[3][1]['outcome'], 'blocked')
        finally:
            http.shutdown()
            http.server_close()
            thread.join(timeout=2)
