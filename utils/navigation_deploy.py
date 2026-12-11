"""Benchmark-side synchronous VLN loop; no model or simulator construction.

See CONTRIBUTING.md (Deployment) for the environment contract.
The caller owns the environment, WS client and exclusive episode access.
"""

from collections.abc import Mapping

from LivinPolicyLab.utils.navigation import navigation_result


def eval_one_episode(TASK_ENV, model_client):
    """Reset model state, then execute whole navigation results synchronously.

    TASK_ENV.take_action accepts {trajectory, stop}, including terminal STOP,
    and returns after execution completes or the environment interrupts it.
    Scoring and environment reset belong to the benchmark. Exceptions propagate.
    """
    model_client.call(func_name="reset")
    pending_stage = None
    while not TASK_ENV.is_episode_end():
        obs = TASK_ENV.get_obs()
        if pending_stage is not None:
            model_client.call(func_name="advance_stage", obs={
                "instruction": obs["instruction"], "stage_index": pending_stage,
            })
            pending_stage = None
        model_client.call(func_name="update_obs", obs=obs)
        result = model_client.call(func_name="get_action")
        if not isinstance(result, Mapping) or set(result) != {"trajectory", "stop"}:
            raise ValueError("navigation response must contain exactly trajectory and stop")
        action = navigation_result(result["trajectory"], stop=result["stop"])
        # An external budget/termination may expire while waiting for inference.
        if TASK_ENV.is_episode_end():
            return
        execution = TASK_ENV.take_action(action)
        if isinstance(execution, Mapping) and execution.get("event") == "stage_complete":
            pending_stage = execution["stage_index"]
        # A staged benchmark may consume STOP without ending the episode.
        # Continue this same loop so model history survives the instruction change.
        if action["stop"] and TASK_ENV.is_episode_end():
            return
