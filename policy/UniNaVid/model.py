"""VLN-CE action cadence over a model-only Uni-NaVid generation backend."""

from collections import deque
import math

from LivinPolicyLab.utils.navigation import ObservationReader, discrete_action_result
from LivinPolicyLab.utils.navigation_stages import NavigationStageModel


class Model(NavigationStageModel):
    def __init__(self, model_cfg, *, backend=None):
        self.reader = ObservationReader(model_cfg["observation_fields"])
        self.forward_step_m = float(model_cfg.get("forward_step_m", 0.25))
        self.turn_angle_rad = math.radians(float(model_cfg.get("turn_angle_deg", 30)))
        if any(
            not math.isfinite(value) or value <= 0
            for value in (self.forward_step_m, self.turn_angle_rad)
        ):
            raise ValueError("forward_step_m and turn_angle_deg must be finite and positive")
        if backend is None:
            from .backend import UniNaVidBackend

            backend = UniNaVidBackend(model_cfg)
        self.backend = backend
        self.reset()

    def reset(self):
        self.stopped = False
        self.frames = []
        self.pending_actions = deque()
        self.instruction = None
        self.has_observation = False
        self.backend.reset()

    def update_obs(self, obs):
        if self.stopped:
            raise ValueError("episode has stopped; call reset first")
        rgb, instruction = self.reader.read(obs)
        if self.instruction is not None and instruction != self.instruction:
            raise ValueError("instruction changed within an episode; call reset first")
        self.instruction = instruction
        # Preserve new frames even when the next action comes from the queue.
        self.frames.append(rgb)
        self.has_observation = True

    def get_action(self):
        if self.stopped:
            raise ValueError("episode has stopped; call reset first")
        if not self.has_observation:
            raise ValueError("get_action requires a fresh update_obs")
        if not self.pending_actions:
            frames, self.frames = self.frames, []
            try:
                text = self.backend.generate(frames, self.instruction)
                # Match the original VLN-CE parser and its two-action cutoff.
                actions = text.split(" ")[:2]
                if not actions or any(
                    action not in {"forward", "left", "right", "stop"}
                    for action in actions
                ):
                    raise ValueError(f"invalid Uni-NaVid output: {text!r}")
                self.pending_actions.extend(actions)
            except Exception:
                # Generation may already have mutated native feature caches.
                self.reset()
                raise
        action = self.pending_actions.popleft()
        self.has_observation = False
        if action == 'stop':
            self.stopped = True
            self.pending_actions.clear()
            self.frames.clear()
        return discrete_action_result(
            action,
            forward_step_m=self.forward_step_m,
            turn_angle_rad=self.turn_angle_rad,
        )
