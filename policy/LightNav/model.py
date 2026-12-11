"""Reuse LightNav's Python API with the accepted geometric execution mapping."""

from LivinPolicyLab.utils.navigation import ObservationReader, first_pose_result
from LivinPolicyLab.utils.navigation_stages import NavigationStageModel


class Model(NavigationStageModel):
    def __init__(self, model_cfg, *, agent=None):
        self.reader = ObservationReader(model_cfg["observation_fields"])
        if agent is None:
            from lightnav.tracking import build_tracking_agent

            if not model_cfg.get("model_path"):
                raise ValueError("model_path must point to a LightNav checkpoint")
            options = {
                key: model_cfg[key]
                for key in (
                    "backend", "device", "action_tokenizer_bundle", "traj_vocab_path",
                    "K", "horizon", "num_history_frames", "max_new_tokens",
                    "gpu_memory_utilization", "aspect_mode",
                )
                if model_cfg.get(key) is not None
            }
            agent = build_tracking_agent(
                model_cfg["model_path"], task_key="vlnce", **options
            )
        self.agent = agent
        self.reset()

    def reset(self):
        self.stopped = False
        self.instruction = None
        self.has_observation = False
        self.agent.reset("")

    def update_obs(self, obs):
        if self.stopped:
            raise ValueError("episode has stopped; call reset first")
        rgb, instruction = self.reader.read(obs)
        if self.instruction is not None and instruction != self.instruction:
            raise ValueError("instruction changed within an episode; call reset first")
        if self.instruction is None:
            self.agent.reset(instruction)
        self.instruction = instruction
        self.agent.observe(rgb)
        self.has_observation = True

    def get_action(self):
        if self.stopped:
            raise ValueError("episode has stopped; call reset first")
        if not self.has_observation:
            raise ValueError("get_action requires a fresh update_obs")
        self.has_observation = False
        try:
            waypoints, _text, _latency = self.agent.predict_waypoints(
                self.instruction, task_type="vlnce_traj"
            )
            result = first_pose_result(waypoints)
            self.stopped = result['stop']
            return result
        except Exception:
            self.reset()
            raise
