# Invalid Action Handling

This specification defines the result of an agent action that cannot be safely executed.

## Invalid Action Conditions

An action is invalid when, for example:

- It selects a branch whose guard fails.
- A required test in the selected path fails.
- A required guard cannot be evaluated safely.
- A guarded choice has no enabled path.
- A correctly structured action contains a value outside its declared `Box` or `Discrete` space.

The environment must not retain state changes from a rejected action. It must not silently replace or repair the agent's action.

## Invalid-Selection Modes

When masking is enabled, the environment first provides guard eligibility so a mask-aware agent can avoid disabled selections. The final action must still be validated, including when a mask is stale or ignored. Masking does not replace later safety checks. Disabling masking for evaluation leaves this validation and the configured invalid-action behavior in place.

For a selected guarded branch whose leading test fails:

- `invalid_action_mode='penalize'` is the planned default. Reject the action and apply the invalid-action penalty.
- `invalid_action_mode='repair'` selects the first enabled branch in source order. Report the original action and replacement, and apply the configurable `repair_penalty` (default `0.0`).

Repair applies only to a disabled branch selection. If no branch is enabled, a later safety test fails, or a value is outside its declared space, reject the action. Do not retry another branch after a later test fails. Structurally malformed actions remain validation errors.

The current two-level nested guarded implementation does not support repair and rejects that configuration. Simple guarded choices retain their existing repair behavior; see [Future Implementation](./future-implementation.md).

## Gymnasium Step Result

For a semantic control-flow failure that is not repaired:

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
| `action_repaired` | Whether the environment replaced a disabled selection before the failure. |

These fields must be present for semantic invalid-action failures; values may be `None` only when the corresponding information cannot be determined.

The environment also exposes general failure diagnostics without replacing `termination_reason` or `invalid_action_reason`:

| Key | Meaning |
| --- | --- |
| `failure_category` | `controller_test`, `invalid_action`, `loop_invariant`, `safety_postcondition`, `ode_solver`, or `model_termination`. |
| `failure_stage` | The existing guarded stage when available, such as `disabled_guard`, `later_test`, or `prefix`; `invalid_action_stage` remains available for compatibility. |
| `failure_predicate` | The named predicate that failed, when available. |
| `failure_expression` | The failed expression when available, including a readable controller test or model predicate call. |

Controller tests are reported for both guarded and legacy agent-mode controllers. A failed leading guarded test is distinguished from a later test by `invalid_action_stage`. Model failures are reported separately from controller rejections, and ODE domain failures include the domain expression when available.

For a successful repair, include `attempted_action`, the replacement `control_action`, and `action_repaired=True` in `info`. If a repaired branch later fails a safety test, report the repair and reject the action.

## Acceptance Criteria

- Rejected actions terminate without retaining their assignments.
- The configured penalty is returned, including when overridden or set to zero.
- The Gymnasium flags are exactly `terminated=True` and `truncated=False`.
- Diagnostics identify the action and why it failed.
- Disabled selections are repaired only when explicitly configured, and the repair is reported.
