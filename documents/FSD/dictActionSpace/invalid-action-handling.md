# Invalid Action Handling

This specification defines the result of an agent action that cannot be safely executed.

## Invalid Action Conditions

An action is invalid when, for example:

- It selects a branch whose guard fails.
- A required test in the selected path fails.
- A required guard cannot be evaluated safely.
- An environment-resolved choice has no enabled path.
- A correctly structured action contains a value outside its declared `Box` or `Discrete` space.

The environment must not execute assignments from an invalid path and must not silently replace or repair the agent's action.

## Gymnasium Step Result

For a semantic control-flow failure:

- Return `terminated=True`.
- Return `truncated=False`.
- Return `invalid_action_penalty` as the reward for that step; it replaces the normal step reward.
- Do not advance the environment by executing the invalid action.

Expose `invalid_action_penalty` as an environment configuration setting. Its default is `-100.0`. Developers may override it to tune the learning signal. Setting it to `0.0` disables the penalty but does not disable termination.

Structurally malformed actions—such as missing or extra keys, invalid nesting, or values of the wrong shape or type—must produce a clear validation error before control-flow execution. Correctly structured actions with out-of-range values use the invalid-action termination and penalty behavior above.

## `info` Diagnostics

For a semantic invalid-action termination, include:

| Key | Required value |
| --- | --- |
| `termination_reason` | Stable code identifying the termination, such as `control_flow:test_condition_failed`. |
| `control_flow_info` | Stable control-flow failure code. |
| `invalid_action_reason` | Human-readable explanation, including the failed or unevaluable guard when available. |
| `attempted_action` | The original action supplied by the agent. |
| `selected_branch` | The selected branch path, when available. |
| `action_repaired` | `False`. |

These fields must be present for semantic invalid-action failures; values may be `None` only when the corresponding information cannot be determined.

## Acceptance Criteria

- Invalid actions terminate without executing their assignments.
- The configured penalty is returned, including when overridden or set to zero.
- The Gymnasium flags are exactly `terminated=True` and `truncated=False`.
- Diagnostics identify the action and why it failed.
- Invalid actions are never silently resampled, repaired, or replaced.
