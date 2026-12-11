"""SuperNav serves no learned navigation model; its agent runs from deploy.py."""


from .geometry import validate_policy_config


class Model:
    def __init__(self, config):
        validate_policy_config(config)
        self.config = config

    def reset(self):
        return None

    def update_obs(self, obs):
        raise RuntimeError("SuperNav receives observations through its tool bridge, not update_obs")

    def get_action(self):
        raise RuntimeError("SuperNav actions come from the agent launched by deploy.py, not get_action")
