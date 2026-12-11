"""Pinned native X-NavDP inference; model math and episode memory stay upstream."""
import importlib
from pathlib import Path
import sys
from types import ModuleType

import numpy as np


def native_module(source):
    source = Path(source).resolve()
    if not (source / 'policy_network_embodiment.py').is_file():
        raise ValueError('source_path must be X-NavDP baselines/x-navdp/eval/src')
    # Isolate generic upstream names (policy_agent, eval, src) from other adapters.
    name = '_livinpolicylab_xnavdp_native'
    if name in sys.modules:
        if list(sys.modules[name].__path__) != [str(source)]:
            raise ValueError('A different native XNavDP source is already imported')
    else:
        package = ModuleType(name)
        package.__path__ = [str(source)]
        sys.modules[name] = package
    return importlib.import_module(name + '.policy_agent'), importlib.import_module(
        name + '.policy_network_embodiment')


def clip_pointgoal(goals):
    """Native 25 m clipping with a defined value for an exactly zero goal."""
    norms = np.linalg.norm(goals, axis=1, keepdims=True)
    return goals * (25. / np.maximum(norms, 25.))


def pointnav_weights(weights, expected):
    """Exclude only released non-PointNav/training heads absent from native eval."""
    extra = set(weights) - set(expected)
    allowed_scalars = {'log_alpha', 'critic_head.weight', 'critic_head.bias'}
    unknown = {key for key in extra if key not in allowed_scalars and not
               key.startswith(('pixel_encoder.', 'image_encoder.'))}
    if unknown:
        raise ValueError('Unknown XNavDP checkpoint keys: ' + str(sorted(unknown)))
    return {key: value for key, value in weights.items() if key not in extra}, sorted(extra)


class NativeBackend:
    def __init__(self, config):
        import torch
        embodiments = {'wheeled': 0, 'humanoid': 1, 'quadruped': 2}
        embodiment = config.get('embodiment', 'humanoid')
        if embodiment not in embodiments:
            raise ValueError('embodiment must be wheeled, humanoid or quadruped')
        agent_module, network_module = native_module(config['source_path'])
        # Explicit keyword arguments avoid upstream's positional device argument
        # occupying the network's channels slot. Require every inference tensor.
        agent = agent_module.NavDP_Agent.__new__(agent_module.NavDP_Agent)
        self.agent = agent
        agent.device = config.get('device', 'cuda:0')
        agent.predict_size, agent.image_size, agent.memory_size = 24, 224, 8
        agent.embodiment, agent.is_real = embodiments[embodiment], False
        agent.image_intrinsic = np.eye(3)  # Unused when diagnostics are disabled.
        agent.navi_former = network_module.NavDP_Policy_Embodiment(
            image_size=224, memory_size=8, predict_size=24, temporal_depth=16,
            heads=8, token_dim=384, device=agent.device)
        weights = torch.load(config['model_path'], map_location='cpu', weights_only=True)
        weights, self.ignored_checkpoint_keys = pointnav_weights(weights, agent.navi_former.state_dict())
        agent.navi_former.load_state_dict(weights, strict=True)
        agent.navi_former.to(agent.device).eval().requires_grad_(False)
        # Keep inference and state updates intact, but skip expensive debug plots.
        agent.project_trajectory_2d = lambda *args: np.zeros((1, 1, 3), np.uint8)
        agent._trajectory_debug_panel = lambda *args: np.zeros((1, 1, 3), np.uint8)
        agent.process_pointgoal = clip_pointgoal

    def reset(self):
        self.agent.reset(1)  # Clears 40-frame G1 history, stuck and guidance state.

    def predict(self, inputs):
        import torch
        odometry = inputs['odometry']
        x, y = odometry['xy']
        yaw = float(odometry['yaw'])
        pos = np.array([[x, y, 0.]], dtype=np.float64)
        quat = np.array([[0., 0., np.sin(yaw / 2), np.cos(yaw / 2)]], dtype=np.float64)
        goal = np.array([[*inputs['pointgoal'], 0.]], dtype=np.float32)
        # Guidance explicitly differentiates w.r.t. diffusion actions. A blanket
        # inference_mode/no_grad (as used by plain NavDP) breaks native X-NavDP.
        with torch.inference_mode(False), torch.enable_grad():
            selected, candidates, values, _ = self.agent.step_pointgoal_with_guidance(
                goal, inputs['rgb'][None], inputs['depth'][None, :, :, None].copy(), pos, quat)
        return dict(trajectory=selected[0], candidates=candidates[0], critic_values=values[0])
