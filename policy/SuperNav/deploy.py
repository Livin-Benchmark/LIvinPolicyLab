"""SuperNav benchmark entrypoint: the agent loop runs beside the simulator client.

The served model is a stub. This entrypoint starts a loopback tool bridge over
TASK_ENV, launches the SuperNav Codex agent in its own environment, and executes the
agent's tool calls on this thread until STOP or the benchmark ends the episode.
"""

import os
from pathlib import Path
import signal
import subprocess
import time

import yaml

from LivinPolicyLab.utils.observation_config import policy_observations

from .bridge import LivinBridge, write_json
from .geometry import validate_policy_config

POLICY_DIR = Path(__file__).resolve().parent
LIVINPOLICYLAB_ROOT = POLICY_DIR.parents[1]


REQUIRES_SCENE_QUERIES = True


def load_config(path=None):
    path = Path(path or os.environ.get("SUPERNAV_CONFIG") or POLICY_DIR / "deploy.yml").expanduser()
    path = (path if path.is_absolute() else LIVINPOLICYLAB_ROOT / path).resolve()
    return path, yaml.safe_load(path.read_text(encoding="utf-8"))


def _resolve(value, variable):
    path = Path(os.environ.get(variable) or value).expanduser()
    return path if path.is_absolute() else LIVINPOLICYLAB_ROOT / path


def _terminate(process, grace_s):
    if process.poll() is not None:
        return
    try:
        process.wait(timeout=grace_s)
        return
    except subprocess.TimeoutExpired:
        pass
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def eval_one_episode(TASK_ENV, model_client):
    """Run one SuperNav episode; STOP must come from the agent, never from this loop."""
    config_path, config = load_config()
    validate_policy_config(config)
    if policy_observations(model_client.server_info) != policy_observations(config):
        raise ValueError("SuperNav observations differ from the server handshake; restart with the same deploy config")
    model_client.call(func_name="reset")
    python = _resolve(config["supernav_env"], "SUPERNAV_ENV") / "bin/python"
    if not python.is_file():
        raise FileNotFoundError(f"SuperNav environment is missing: {python}; run policy/SuperNav/install.sh")
    trace_root = os.environ.get("SUPERNAV_TRACE_DIR")
    trace_dir = Path(trace_root).resolve() if trace_root else _resolve(config["result_dir"], "SUPERNAV_RESULT_DIR") / (
        time.strftime("%Y%m%d-%H%M%S") + f"-{os.getpid()}")
    trace_dir.mkdir(parents=True, exist_ok=False)
    from env.trajectory_executor.action_limits import ActionLimits
    action_limits = ActionLimits(**config.get('action_limits', {}))
    bridge = LivinBridge(TASK_ENV,
                         native_geometry_source=_resolve(config['source_path'], 'SUPERNAV_SOURCE'),
                         native_turn_tolerance_degrees=config.get('native_turn_tolerance_degrees'),
                         merge_collinear_path=config.get('merge_collinear_path', False),
                         action_limits=action_limits,
                         geometry=config["geometry"],
                         trace_path=trace_dir / "tool_trace.jsonl")
    process = None
    outcome = dict(trace_dir=str(trace_dir), config=str(config_path))
    from .native_skills import adapter_contract
    from dataclasses import asdict
    outcome.update(adapter_contract=adapter_contract(config), action_limits=asdict(action_limits),
                   geometry_backend=config['geometry_backend'],
                   native_geometry=config['native_geometry'])
    try:
        instruction = bridge.observe()["instruction"]
        port = bridge.start()
        instruction_file = trace_dir / "instruction.txt"
        instruction_file.write_text(instruction, encoding="utf-8")
        environment = dict(os.environ, PYTHONPATH=str(LIVINPOLICYLAB_ROOT.parent), PYTHONDONTWRITEBYTECODE="1")
        episode_seed = getattr(TASK_ENV, "seed", None)
        if episode_seed is not None:
            outcome["seed"] = episode_seed
        for name in ("CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH", "PYTHONHOME", "LIVINPOLICYLAB_SEED"):
            environment.pop(name, None)
        command = [str(python), "-m", "LivinPolicyLab.policy.SuperNav.agent_runner", "--config", str(config_path),
                   "--bridge-port", str(port), "--run-dir", str(trace_dir / "agent"),
                   "--instruction-file", str(instruction_file)]
        with (trace_dir / "agent_runner.log").open("w") as log:
            process = subprocess.Popen(command, cwd=LIVINPOLICYLAB_ROOT.parent, env=environment, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            bridge.serve(lambda: process.poll() is None)
            # After STOP or a benchmark termination, let the agent write its summary.
            _terminate(process, float(config.get("agent_exit_grace_s", 60)))
        outcome.update(agent_returncode=process.returncode, episode_end=TASK_ENV.is_episode_end(),
                       **bridge.summary())
        if not TASK_ENV.is_episode_end():
            raise RuntimeError(f"SuperNav agent exited with code {process.returncode} before STOP; "
                               f"see {trace_dir}")
    finally:
        if process is not None and process.poll() is None:
            _terminate(process, 0)
        bridge.close()
        write_json(trace_dir / "episode.json", outcome)
