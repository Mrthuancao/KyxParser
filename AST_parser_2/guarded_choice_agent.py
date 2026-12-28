from typing import Any, Callable, Optional

import numpy as np


ValuePolicy = Callable[[Any], dict[str, Any]]
BranchPolicy = Callable[[Any, dict[str, Any], Optional[np.ndarray]], int]
NestedBranchPolicy = Callable[[Any, dict[str, Any], tuple[int, ...], Optional[np.ndarray]], int]


class GuardedChoiceAgentAdapter:
    def __init__(
        self,
        value_policy: ValuePolicy,
        branch_policy: BranchPolicy,
        use_action_mask: bool = True,
        nested_branch_policy: Optional[NestedBranchPolicy] = None,
    ):
        self.value_policy = value_policy
        self.branch_policy = branch_policy
        self.use_action_mask = use_action_mask
        self.nested_branch_policy = nested_branch_policy

    def act(self, observation, env):
        nested_fields = self._nested_fields(env)
        if nested_fields and self.nested_branch_policy is None:
            raise ValueError("A nested branch policy is required for nested guarded action spaces.")
        values = self._validated_values(self.value_policy(observation), env)
        mask = env.action_masks(values) if self.use_action_mask else None
        self._validate_mask(mask, env.action_space['branch'].n)
        branch = self.branch_policy(observation, values, mask)
        self._validate_branch(branch, mask, env.action_space['branch'].n)
        action: dict[str, Any] = {'branch': int(branch), 'values': values}
        action.update({name: {'branch': 0} for name in nested_fields})
        selected_field = f'branch_{branch}'
        if selected_field in nested_fields:
            action[selected_field] = {
                'branch': self._select_nested_branch(observation, values, int(branch), env)
            }
        return action

    @staticmethod
    def _nested_fields(env):
        fields = set(env.action_space.spaces)
        if not {'branch', 'values'}.issubset(fields):
            raise ValueError("Unsupported guarded action space.")
        nested_fields = [
            f'branch_{index}' for index in range(env.action_space['branch'].n)
            if f'branch_{index}' in fields
        ]
        if fields != {'branch', 'values', *nested_fields}:
            raise ValueError("Unsupported guarded action space.")
        return nested_fields

    def _select_nested_branch(self, observation, values, parent, env):
        if self.nested_branch_policy is None:
            raise ValueError("A nested branch policy is required for nested guarded action spaces.")
        branch_path = (parent,)
        mask = env.action_masks(values, branch_path=branch_path) if self.use_action_mask else None
        branch_count = env.action_space[f'branch_{parent}']['branch'].n
        self._validate_mask(mask, branch_count)
        branch = self.nested_branch_policy(observation, values, branch_path, mask)
        self._validate_branch(branch, mask, branch_count)
        return int(branch)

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

    def _validate_mask(self, mask, branch_count):
        if mask is None:
            return
        if mask.shape != (branch_count,):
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
