"""Policy startup seeding and the episode reset contract."""
import os
import random
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np

from client_server.ws.protocol.client import PolicyEvalClient, PolicyEvalClientConfig
from client_server.ws.protocol.messages import MessageType
from LivinPolicyLab.utils.seeding import seed_everywhere, validate_seed


class ResetContractTests(unittest.IsolatedAsyncioTestCase):
    async def test_reset_sends_trial_identity(self):
        client = PolicyEvalClient(PolicyEvalClientConfig(url="ws://fixture", evaluation_id="test"))
        with patch.object(client, "request", AsyncMock()) as request:
            await client.reset(trial_id="trial", action_case_id="case", repeat_index=2)
        request.assert_awaited_once_with(
            MessageType.RESET, {"trial_id": "trial"}, action_case_id="case", trial_id="trial", repeat_index=2
        )


class SeedUtilityTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ, dict(os.environ))
        environment.start()
        self.addCleanup(environment.stop)

    def test_service_seeds_before_model_import_and_construction(self):
        import setup_policy_server
        observed = []

        def importer(*args):
            observed.append(random.random())
            def model(config):
                observed.append(random.random())
                self.assertEqual(config["seed"], 23)
                return object()
            return SimpleNamespace(Model=model)

        class Server:
            def __init__(self, *args):
                pass
            async def serve_forever(self):
                pass

        with patch("client_server.ws.model_server.PolicyServer", Server), \
             patch.object(setup_policy_server.importlib, "import_module", side_effect=importer):
            for _ in range(2):
                setup_policy_server.main({"policy_name": "Fixture", "port": 19000, "seed": 23})
        self.assertEqual(observed[:2], observed[2:])
        rng = random.Random(23)
        self.assertEqual(observed[:2], [rng.random(), rng.random()])

    def test_python_numpy_torch_streams_and_bounds(self):
        try:
            import torch
        except ImportError:
            torch = None

        def draw():
            values = [random.random(), float(np.random.random())]
            if torch is not None:
                values += torch.rand(4).tolist()
                if torch.cuda.is_available():
                    values += torch.rand(4, device="cuda").tolist()
            return values

        seed_everywhere(23)
        first = draw()
        seed_everywhere(67)
        other = draw()
        seed_everywhere(23)
        self.assertEqual(first, draw())
        self.assertNotEqual(first, other)
        self.assertEqual(validate_seed(2**32 - 1), 2**32 - 1)
