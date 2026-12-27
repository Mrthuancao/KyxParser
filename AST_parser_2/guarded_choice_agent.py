from typing import Any, Callable, Optional

import numpy as np


ValuePolicy = Callable[[Any], dict[str, Any]]
BranchPolicy = Callable[[Any, dict[str, Any], Optional[np.ndarray]], int]


class GuardedChoiceAgentAdapter:
    def __init__(
        self,
        value_policy: ValuePolicy,
        branch_policy: BranchPolicy,
        use_action_mask: bool = True,
    ):
        self.value_policy = value_policy
        self.branch_policy = branch_policy
        self.use_action_mask = use_action_mask

    def act(self, observation, env):
        if set(env.action_space.spaces) != {'branch', 'values'}:
            raise ValueError("This agent adapter does not support nested guarded action spaces.")
        values = self._validated_values(self.value_policy(observation), env)
        mask = env.action_masks(values) if self.use_action_mask else None
        self._validate_mask(mask, env)
        branch = self.branch_policy(observation, values, mask)
        self._validate_branch(branch, mask, env.action_space['branch'].n)
        return {'branch': int(branch), 'values': values}

    def _validated_values(self, proposed_values, env):
        value_space = env.action_space['values']
        if not isinstance(proposed_values, dict) or set(proposed_values) != set(value_space.spaces):
            raise ValueError("Value policy must return exactly the guarded action value keys.")
        values = {}
        for name, value in proposed_values.items():
            if np.asarray(value).shape != () or isinstance(value, (bool, np.bool_)):
                raise ValueError("Guarded action values must be numeric scalars.")
            values[name] = np.asarray(value, dtype=np.float32)
        if not value_space.contains(values):
            raise ValueError("Guarded action values must fit their Gymnasium spaces.")
        return values

    def _validate_mask(self, mask, env):
        if mask is None:
            return
        if mask.shape != (env.action_space['branch'].n,):
            raise ValueError("Guarded action mask does not match the branch selector.")
        if not mask.any():
            raise ValueError("No guarded branch is enabled for the proposed values.")

    @staticmethod
    def _validate_branch(branch, mask, branch_count):
        if isinstance(branch, (bool, np.bool_)) or not isinstance(branch, (int, np.integer)):
            raise ValueError("Branch policy must return an integer branch index.")
        if not 0 <= branch < branch_count:
            raise ValueError("Branch policy returned an out-of-range branch index.")
        if mask is not None and not mask[branch]:
            raise ValueError("Branch policy selected a disabled branch.")
