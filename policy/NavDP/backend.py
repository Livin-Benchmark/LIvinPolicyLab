"""Load pinned upstream NavDP, retaining native history and critic selection."""
from pathlib import Path
import sys

import numpy as np


class NativeBackend:
    def __init__(self, config):
        import torch
        source = Path(config['source_path']).resolve()
        # Upstream uses sibling absolute imports in its inference directory.
        if not (source / 'policy_agent.py').is_file():
            raise ValueError('source_path must contain upstream policy_agent.py')
        existing = sys.modules.get('policy_agent')
        if existing is not None and Path(existing.__file__).resolve().parent != source:
            raise ValueError('A different native NavDP source is already imported')
        sys.path.insert(0, str(source))
        from policy_agent import NavDP_Agent
        from policy_network import NavDP_Policy
        self.agent = NavDP_Agent.__new__(NavDP_Agent)
        agent = self.agent
        agent.device = config.get('device', 'cuda:0')
        agent.predict_size, agent.image_size, agent.memory_size = 24, 224, 8
        agent.image_intrinsic = np.eye(3)  # Only used by disabled upstream visualization.
        agent.navi_former = NavDP_Policy(image_size=224, memory_size=8, predict_size=24,
            temporal_depth=16, heads=8, token_dim=384, device=agent.device)
        weights = torch.load(config['model_path'], map_location='cpu', weights_only=True)
        extra = set(weights) - set(agent.navi_former.state_dict())
        allowed = {'pixel_aux_head.weight', 'pixel_aux_head.bias', 'image_aux_head.weight', 'image_aux_head.bias'}
        if extra - allowed:
            raise ValueError('Unknown checkpoint keys: ' + str(sorted(extra - allowed)))
        for key in extra:
            del weights[key]
        agent.navi_former.load_state_dict(weights, strict=True)
        agent.navi_former.to(agent.device).eval()
        agent.project_trajectory = lambda *args: None
        self.threshold = float(config.get('critic_threshold', -3.))

    def reset(self):
        self.agent.reset(1, self.threshold)

    def predict(self, inputs):
        import torch
        goal = np.array([*inputs['pointgoal'], 0.], dtype=np.float32)
        with torch.inference_mode():
            selected, candidates, values, _ = self.agent.step_pointgoal(
                goal[None], inputs['rgb'][None], inputs['depth'][None, :, :, None].copy())
        # This native API has no STOP output. stop_threshold means recovery.
        return dict(trajectory=selected[0], candidates=candidates[0], critic_values=values[0])
