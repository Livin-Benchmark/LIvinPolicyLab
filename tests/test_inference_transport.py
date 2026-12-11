"""CPU checks of existing transport behavior, not a VLN message specification."""

import asyncio
import unittest
from uuid import uuid4

import numpy as np
from websockets.asyncio.client import connect

from client_server.ws.model_client import WsModelClient
from client_server.ws.model_server import PolicyServer, PolicyServerConfig
from client_server.ws.protocol.client import PolicyEvalClient, PolicyEvalClientConfig
from client_server.ws.protocol.codec import decode_envelope, encode_frame
from client_server.ws.protocol.exceptions import WsError
from client_server.ws.protocol.messages import MessageType
from client_server.ws.protocol.schemas import Frame
from LivinPolicyLab.utils.process_data import encode_image_bit


class RecordingPolicy:
    """Select fixture fields and expose history through an opaque result."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.sample_ids = []
        self.rgb = None

    def update_obs(self, obs):
        sample_id = obs["sample_id"]
        rgb = obs["vision"]["fixture_camera"]["color"]
        self.sample_ids.append(sample_id)
        self.rgb = rgb

    def get_action(self):
        return {"sample_ids": list(self.sample_ids), "rgb": self.rgb}

    def prepare_case(self, case_meta):
        return case_meta

    def on_trial_end(self, result):
        return result


def observation(sample_id, *, encoded=False):
    rgb = np.full((16, 16, 3), [180, 45, 15], dtype=np.uint8)
    return {
        "sample_id": sample_id,
        "vision": {
            "fixture_camera": {
                "color": encode_image_bit(rgb) if encoded else rgb,
                "depth": np.ones((16, 16), dtype=np.float32),
            }
        },
        "unused_state": {"value": 42},
    }


class InferenceTransportTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.server = PolicyServer(
            RecordingPolicy(), PolicyServerConfig(host="127.0.0.1", port=0)
        )
        await self.server.start()
        self.addAsyncCleanup(self.server.stop)
        self.client = PolicyEvalClient(
            PolicyEvalClientConfig(
                url=self.server.url,
                evaluation_id="transport-fixture",
                max_connect_attempts=1,
                connect_timeout_s=2,
                handshake_timeout_s=2,
                request_timeout_s=2,
                close_timeout_s=2,
            )
        )
        self.addAsyncCleanup(self.client.close)
        await self.client.connect()

    async def test_redundant_observations_and_arrays_survive_rpc(self):
        obs = observation(1)
        await self.client.call("update_obs", obs, trial_id="episode-a")
        result = await self.client.call("get_action", trial_id="episode-a")
        self.assertEqual(result.payload["result"]["sample_ids"], [1])
        np.testing.assert_array_equal(
            result.payload["result"]["rgb"], obs["vision"]["fixture_camera"]["color"]
        )

    async def test_encoded_rgb_is_decoded_before_inference(self):
        response = await self.client.infer(observation(1, encoded=True))
        result = response.payload["actions"]
        self.assertEqual(result["sample_ids"], [1])
        rgb = result["rgb"]
        self.assertEqual(rgb.dtype, np.dtype("uint8"))
        self.assertEqual(rgb.shape, (16, 16, 3))
        # JPEG is lossy; a channel reversal differs by 165, not this tolerance.
        np.testing.assert_allclose(rgb[8, 8], [180, 45, 15], atol=3)

    async def test_reset_clears_history_between_two_episodes(self):
        for trial_id in ("episode-a", "episode-b"):
            await self.client.reset(trial_id=trial_id)
            first = await self.client.infer(observation(1), trial_id=trial_id)
            second = await self.client.infer(observation(2), trial_id=trial_id)
            self.assertEqual(first.payload["actions"]["sample_ids"], [1])
            self.assertEqual(second.payload["actions"]["sample_ids"], [1, 2])

    async def test_lifecycle_hooks_receive_metadata(self):
        prepared = await self.client.prepare_case(
            "case-a", case_meta={"instruction": "fixture instruction"}
        )
        self.assertEqual(
            prepared.payload["result"]["instruction"], "fixture instruction"
        )
        self.assertEqual(prepared.payload["result"]["action_case_id"], "case-a")
        ended = await self.client.trial_end(
            trial_id="episode-a", result={"fixture_success": True}
        )
        self.assertTrue(ended.payload["result"]["fixture_success"])
        self.assertEqual(ended.payload["result"]["trial_id"], "episode-a")

    async def test_duplicate_request_after_reconnect_does_not_repeat_history(self):
        frame = Frame(
            message_type=MessageType.INFER,
            request_id=uuid4().hex,
            evaluation_id="transport-fixture",
            trial_id="episode-a",
            payload={"observation": observation(7)},
        )
        # Two actual connections resend the same wire request after handshake.
        for _ in range(2):
            async with connect(self.server.url, compression=None) as ws:
                hello = Frame(
                    message_type=MessageType.HELLO,
                    request_id=uuid4().hex,
                    evaluation_id="transport-fixture",
                )
                await ws.send(encode_frame(hello))
                ack = decode_envelope(await asyncio.wait_for(ws.recv(), timeout=2))
                self.assertEqual(ack.message_type, MessageType.HELLO_ACK)
                await ws.send(encode_frame(frame))
                reply = decode_envelope(await asyncio.wait_for(ws.recv(), timeout=2))
                self.assertEqual(reply.message_type, MessageType.INFER_RESULT)
                self.assertEqual(reply.payload["actions"]["sample_ids"], [7])
        result = await self.client.infer(observation(8), trial_id="episode-a")
        self.assertEqual(result.payload["actions"]["sample_ids"], [7, 8])

    async def test_invalid_model_input_is_an_error_and_reset_recovers(self):
        with self.assertLogs("client_server.ws.model_server", level="ERROR"):
            with self.assertRaises(WsError):
                await self.client.infer({"unused_state": 42})
        await self.client.reset(trial_id="episode-b")
        result = await self.client.infer(observation(1), trial_id="episode-b")
        self.assertEqual(result.payload["actions"]["sample_ids"], [1])

    async def test_sync_benchmark_client_uses_existing_call_interface(self):
        def run_episode():
            with WsModelClient(
                url=self.server.url,
                evaluation_id="sync-fixture",
                trial_id="episode-a",
                max_connect_attempts=1,
                connect_timeout_s=2,
                handshake_timeout_s=2,
                request_timeout_s=2,
                close_timeout_s=2,
            ) as client:
                client.call("reset")
                client.call("update_obs", observation(9, encoded=True))
                return client.call("get_action")

        result = await asyncio.to_thread(run_episode)
        self.assertEqual(result["sample_ids"], [9])
        np.testing.assert_allclose(result["rgb"][8, 8], [180, 45, 15], atol=3)


if __name__ == "__main__":
    unittest.main()
