"""Real checkpoint + loopback RPC smoke check, using synthetic observations.

Run from the checkout: python -m scripts.smoke_navigation --config-path ... --overrides ...
This checks loading, generation, serialization, and reset, not navigation quality.
"""

import asyncio
import importlib
import json

import numpy as np

from client_server.ws.model_server import PolicyServer, PolicyServerConfig
from client_server.ws.protocol.client import PolicyEvalClient, PolicyEvalClientConfig
from setup_policy_server import parse_args_and_config
from LivinPolicyLab.utils.navigation import navigation_result
from LivinPolicyLab.utils.process_data import encode_image_bit


async def check(config):
    server = None
    url = config.get("server_url")
    if not url:
        module = importlib.import_module(f"LivinPolicyLab.policy.{config['policy_name']}.model")
        model = module.Model(config)
        server = PolicyServer(model, PolicyServerConfig(host="127.0.0.1", port=0))
        await server.start()
        url = server.url
    client = PolicyEvalClient(PolicyEvalClientConfig(
        url=url, evaluation_id="local-model-smoke", max_connect_attempts=1,
        request_timeout_s=180,
    ))
    try:
        await client.connect()
        for episode in range(2):
            trial_id = f"synthetic-{episode}"
            await client.reset(trial_id=trial_id)
            for step in range(3):
                rgb = np.full((480, 640, 3), 80 + 10 * step, dtype=np.uint8)
                values = {
                    "rgb": encode_image_bit(rgb),
                    "instruction": "Move forward.",
                }
                obs = {}
                for field, path in config["observation_fields"].items():
                    target = obs
                    for key in path[:-1]:
                        target = target.setdefault(key, {})
                    target[path[-1]] = values[field]
                response = await client.infer(obs, trial_id=trial_id, step=step)
                result = response.payload["actions"]
                validated = navigation_result(result["trajectory"], stop=result["stop"])
                if result != validated:
                    raise ValueError(f"unexpected navigation result: {result!r}")
                print(json.dumps({
                    "episode": episode, "step": step, "result": result,
                    "latency_ms": response.payload["latency_ms"],
                }), flush=True)
                if result["stop"]:
                    break
            await client.trial_end(trial_id=trial_id, result={"synthetic_smoke": True})
    finally:
        await client.close()
        if server is not None:
            await server.stop()


if __name__ == "__main__":
    asyncio.run(check(parse_args_and_config()))
