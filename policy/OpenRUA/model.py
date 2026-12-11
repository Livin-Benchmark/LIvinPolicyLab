"""The native RUA agent runs in deploy.py; this service supplies its configuration."""
from LivinPolicyLab.utils.observation_config import policy_observations


class Model:
    def __init__(self, config):
        self.config = config
        observations = policy_observations(config)
        if observations.get("state") != ["g1"]:
            raise ValueError("OpenRUA requires observations.state: [g1]")
        required = {"color", "depth", "intrinsic_matrix", "camera_to_base"}
        if any(set(view["fields"]) != required or view["depth"]["normalize_depth"]
               for view in observations["cameras"].values()):
            raise ValueError("OpenRUA requires calibrated RGB-D in meters")

    def reset(self):
        return None

    def update_obs(self, obs):
        raise RuntimeError("OpenRUA observes through its native environment backend")

    def get_action(self):
        raise RuntimeError("Use OpenRUA.deploy.eval_one_episode")
