"""Verify LightNav-0 deployment, lifecycle and encoded-image output boundary."""
import unittest

from test_policy_deployment import DeploymentChecks
import numpy as np

from client_server.ws.model_server import PolicyServer, PolicyServerConfig
from client_server.ws.protocol.client import PolicyEvalClient, PolicyEvalClientConfig
from client_server.ws.protocol.exceptions import WsError
from LivinPolicyLab.policy.LightNav.model import Model
from LivinPolicyLab.utils.process_data import encode_image_bit
from test_navigation_adapters import FIELDS, WaypointAgent


class LightNavDeploymentTests(DeploymentChecks, unittest.TestCase):
    policy_name = 'LightNav'
    env_prefix = 'LIGHTNAV'


class LightNavOutputWireTests(unittest.IsolatedAsyncioTestCase):
    async def test_stop_and_malformed_output_over_encoded_image_rpc(self):
        agent = WaypointAgent(np.zeros((10, 3)))
        model = Model({'observation_fields': FIELDS}, agent=agent)
        server = PolicyServer(model, PolicyServerConfig(host='127.0.0.1', port=0))
        await server.start()
        self.addAsyncCleanup(server.stop)
        client = PolicyEvalClient(PolicyEvalClientConfig(
            url=server.url, evaluation_id='lightnav-stop-error',
            max_connect_attempts=1, request_timeout_s=2, close_timeout_s=2))
        self.addAsyncCleanup(client.close)
        await client.connect()
        obs = {'instruction': 'go', 'vision': {'front': {'color': encode_image_bit(
            np.zeros((8, 8, 3), np.uint8))}}}
        await client.reset(trial_id='stop')
        response = await client.infer(obs, trial_id='stop')
        self.assertEqual(response.payload['actions'], {'trajectory': [], 'stop': True})
        with self.assertLogs('client_server.ws.model_server', level='ERROR'):
            with self.assertRaisesRegex(WsError, 'has stopped'):
                await client.infer(obs, trial_id='stop', step=1)
        await client.reset(trial_id='malformed')
        agent.waypoints = [[np.nan, 0, 0]]
        with self.assertLogs('client_server.ws.model_server', level='ERROR'):
            with self.assertRaisesRegex(WsError, 'finite'):
                await client.infer(obs, trial_id='malformed')
        self.assertEqual(agent.frames, [])
        self.assertIsNone(model.instruction)
