"""One native action per fresh observation; explicit STOP and episode reset."""
import math
from LivinPolicyLab.utils.navigation import ObservationReader, discrete_action_result
from LivinPolicyLab.utils.navigation_stages import NavigationStageModel

ACTIONS = {'MOVE_FORWARD': 'forward', 'TURN_LEFT': 'left', 'TURN_RIGHT': 'right', 'STOP': 'stop'}


class Model(NavigationStageModel):
    def __init__(self, model_cfg, *, backend=None):
        self.reader = ObservationReader(model_cfg['observation_fields'])
        if backend is None:
            from .backend import JanusVLNBackend
            backend = JanusVLNBackend(model_cfg)
        self.backend = backend
        self.reset()

    def reset(self):
        self.rgb = None
        self.instruction = None
        self.stopped = False
        self.backend.reset()

    def update_obs(self, obs):
        rgb, instruction = self.reader.read(obs)
        if self.stopped:
            raise ValueError('episode has stopped; call reset first')
        if self.instruction is not None and instruction != self.instruction:
            raise ValueError('instruction changed within an episode; call reset first')
        self.rgb, self.instruction = rgb, instruction

    def get_action(self):
        if self.rgb is None:
            raise ValueError('get_action requires a fresh update_obs')
        rgb, self.rgb = self.rgb, None
        try:
            text = self.backend.generate(rgb, self.instruction)
            if not isinstance(text, str) or text not in ACTIONS:
                raise ValueError(f'invalid JanusVLN action: {text!r}')
            action = ACTIONS[text]
            self.stopped = action == 'stop'
            return discrete_action_result(action, forward_step_m=0.25, turn_angle_rad=math.radians(15))
        except Exception:
            self.reset()
            raise
