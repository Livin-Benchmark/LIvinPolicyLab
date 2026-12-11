"""InternVLAN1NavDP benchmark entrypoint; model weights stay in the policy service."""

from LivinPolicyLab.utils.navigation_deploy import eval_one_episode as _eval_one_episode


def eval_one_episode(TASK_ENV, model_client):
    """Run one episode against the documented navigation environment contract."""
    return _eval_one_episode(TASK_ENV, model_client)
