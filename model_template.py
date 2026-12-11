# Modified for LivinPolicyLab navigation integration.
"""Optional VLN policy interface; the server also accepts duck-typed models.

Modified from LivinPolicyLab's template for this inference-only fork. Batch methods
are intentionally absent: no multi-episode isolation/batching is implemented.
"""


class ModelTemplate:
    def __init__(self, model_cfg):
        """Load native model resources from deployment configuration."""
        raise NotImplementedError

    def update_obs(self, obs):
        """Select decoded RGB/instruction and append native episode history."""
        raise NotImplementedError

    def get_action(self):
        """Return trajectory/stop using the fixed base_link convention."""
        raise NotImplementedError

    def reset(self):
        """Clear episode history and caches while retaining loaded weights."""
        raise NotImplementedError

    def prepare_case(self, case_meta=None):
        """Optional preparation hook; does not replace reset."""

    def on_trial_end(self, result=None):
        """Optional completion hook; next episode still requires reset."""
