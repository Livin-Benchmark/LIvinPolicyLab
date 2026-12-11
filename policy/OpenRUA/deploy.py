"""Launch upstream RUA with an external G1 backend and a simulator-thread bridge."""
import os
from pathlib import Path
import signal
import subprocess
import time
from uuid import uuid4

from omegaconf import OmegaConf
from LivinPolicyLab.utils.observation_config import policy_observations
from .bridge import Bridge
from .model import Model

ROOT = Path(__file__).resolve().parents[2]


def resolve(value):
    return (ROOT / value).resolve()


def eval_one_episode(TASK_ENV, model_client):
    config_path = resolve(os.environ.get("OPENRUA_CONFIG", "policy/OpenRUA/deploy.yml"))
    config = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
    Model(config)
    if policy_observations(model_client.server_info) != policy_observations(config):
        raise ValueError("OpenRUA observation config differs from the policy server")
    model_client.call(func_name="reset")
    python = resolve(os.environ.get("OPENRUA_ENV", config["rua_env"])) / "bin/python"
    if not python.is_file():
        raise FileNotFoundError(f"Run policy/OpenRUA/install.sh: {python}")
    output = resolve(os.environ.get("OPENRUA_RESULT_DIR", config["result_dir"])) / f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid4().hex[:8]}"
    output.mkdir(parents=True, exist_ok=False)
    bridge = Bridge(TASK_ENV, output / "actions.jsonl", config["max_bridge_requests"])
    process = None
    try:
        url = bridge.start()
        command = [str(python), "-m", "LivinPolicyLab.policy.OpenRUA.agent_runner", "--bridge-url", url,
                   "--groot-source", str(resolve(config["groot_source"])), "--run-dir", str(output),
                   "--model", config["model"], "--max-turns", str(config["max_turns"]),
                   "--timeout-s", str(config["episode_timeout_s"]),
                   "--steps-per-command", str(config["steps_per_command"])]
        environment = dict(os.environ, PYTHONPATH=str(ROOT.parent), PYTHONDONTWRITEBYTECODE="1")
        with (output / "runner.log").open("w") as log:
            process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, start_new_session=True)
            bridge.serve(process, float(config["episode_timeout_s"]))
        if not TASK_ENV.is_episode_end():
            raise RuntimeError(f"RUA exited or exhausted its agent budget before STOP; see {output}")
        if process.poll() not in (None, 0):
            raise RuntimeError(f"RUA failed with exit code {process.returncode}; see {output}")
    finally:
        bridge.close()
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
