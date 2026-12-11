"""Explicit stage continuation for adapters with instruction/STOP episode state."""


class NavigationStageModel:
    """Preserve native history while acknowledging an intermediate STOP.

    Adapters own any extra stage-local transition through ``continue_stage``.
    Ordinary update_obs still rejects instruction changes and post-STOP calls.
    """
    def advance_stage(self, obs):
        if not isinstance(obs, dict) or set(obs) != {'instruction', 'stage_index'}:
            raise ValueError('Stage continuation requires instruction and stage_index')
        instruction, index = obs['instruction'], obs['stage_index']
        if not isinstance(instruction, str) or not instruction.strip() or type(index) is not int or index < 1:
            raise ValueError('Invalid stage instruction or index')
        if not self.stopped:
            raise ValueError('Stage continuation requires a preceding model STOP')
        self.continue_stage(instruction)
        self.instruction = instruction
        self.stopped = False
        return dict(stage_index=index, model_reset=False)

    def continue_stage(self, instruction):
        """Optional adapter hook; never call episode/native reset here."""
