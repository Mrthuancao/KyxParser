# Choice Resolution

This specification defines how the agent selects `++` alternatives and how the environment checks their guards.

## Configuration

Expose `control_choice_mode` as an environment configuration setting:

| Mode | Behavior |
| --- | --- |
| `agent` | The agent selects every `++` alternative; tests execute normally on the selected path. |
| `guarded` | **Planned default.** The agent selects every alternative; the environment checks leading guards at any nesting level and handles disabled selections according to `invalid_action_mode`. |
| `hybrid` | Planned mode: the agent selects every alternative; guarded eligibility handling applies to eligible nested choices while top-level choices retain agent-mode behavior. |

Unsupported mode values must produce a clear configuration error.

Masking is a separate setting, not another `control_choice_mode`. It is planned to be enabled by default for choices eligible for guarded handling. Developers can disable it to evaluate an agent without a mask, without changing `control_choice_mode` or `invalid_action_mode`. The setting and agent-facing interface remain to be defined.

The current implementation defaults to `agent`. Its opt-in `guarded` mode supports a final choice of two or more branches, with or without leading guards, and a limited nested choice described below; see the [implementation diary](../../note/12-17-2026/dict_action_space_implementation.md). A mask preview and prototype mask-aware agents are available for simple choices, but a general masking setting, general guarded choices, and `hybrid` mode are not implemented yet.

## Choice Chains

The agent selects an alternative, even when only one alternative is enabled. An alternative that begins with a test (`? condition;`) is enabled when that test passes. An alternative without a leading test is always enabled, regardless of its position or whether other guards pass. It is not an implicit `else`.

If no alternative is enabled, the action is invalid. Tests appearing after another command are executed when the selected alternative runs; they do not determine guard eligibility.

## Masking and Guard Semantics

- The test at the start of an alternative, if present, determines whether that alternative is enabled. An alternative without a leading test is always enabled.
- In mask mode, the agent proposes the values needed to evaluate the guards before selecting an alternative. The environment evaluates the guards against the current state and proposed values, then provides a mask identifying the enabled alternatives.
- A mask-aware agent uses that mask to select an enabled alternative. The mask must not change the environment state or execute an alternative. If no alternative is enabled, the action is rejected; the agent must not be asked to choose from an all-disabled mask.
- If multiple alternatives are enabled, the agent's selection decides which one runs.
- The environment validates the final action against the actual state and values. If masking is disabled or fails to prevent a disabled selection, `penalize` mode rejects the action; `repair` mode selects the first enabled alternative in source order. The default is `penalize`.
- Remaining tests and commands in the selected alternative execute normally.
- If a later test in the selected alternative fails, the environment does not try another alternative in the chain.
- If no path is enabled, the action is rejected even in repair mode. See [Invalid Action Handling](./invalid-action-handling.md).

Guarded choices retain a `Discrete` action field because the agent must select an alternative, including when exactly one is enabled.

The mask covers leading guards only; it does not certify that later safety tests will pass or make arbitrary continuous values safe. The agent integration must consume the mask before selecting a branch: a Gymnasium `Dict` space alone does not enforce it. The system must not silently claim masking is protecting an agent that cannot consume it. The mask interface must account for the values and controller prefix needed to evaluate each guard, including nested choices, without changing live state. Its general API and handling of choices whose required values are not yet available remain design work.

For the current guarded controllers, callers can use `env.action_masks(values)` before selecting an outer branch, where `values` has the same keys and scalar values as the action's `values` field. It returns a Boolean array in branch order, including all `False` when no branch is enabled; callers must not select from that mask. Invalid values or a failed prefix raise a `ValueError`, and evaluation errors are surfaced. This preview does not select an action, terminate an episode, or make an agent consume the mask. `step()` continues to validate the final action.

`GuardedChoiceAgentAdapter` is a prototype integration for simple and limited nested guarded actions. It asks a value policy for continuous values, passes the observation, proposed values, and outer mask to a branch policy, and rejects disabled selections before calling `step()`. Shared values are returned directly; branch-local values are returned under `branch_i: {'values': {...}}`. For nested action spaces, the caller must also provide `nested_branch_policy(observation, values, branch_path, mask)`. After selecting an outer branch with an inner choice, the adapter requests its mask and calls that policy with shared and selected-branch values; inactive selectors are filled with zero. With `use_action_mask=False`, both policies receive `None` instead of a mask, and final environment validation remains active. This adapter does not train a policy and is not the environment's default masking configuration.

`GuardedChoicePPOAgent` is a training prototype for bounded continuous values and guarded branch selectors. It can learn multiple shared or branch-local values. Callers can select learned value names and supply a provider for remaining values; repeated variable names share one sampled value across branches. The branch heads condition on the proposals and apply each active guard mask before sampling. The outer head and each active inner head are sized from the controller's action space; inactive inner heads are not sampled or trained. The training probability includes all learned values and the selected inner branch when present. `scripts/train_evaluate_guarded_choice_ppo.py` compares masked and unmasked agents on simple two-branch examples; final environment validation stays enabled in both modes. This is not a general hybrid-action PPO implementation.

The comparison reports accepted and rejected actions during training, both per update and in total, alongside evaluation results and averages across seeds. Each training update collects exactly `--steps-per-update` action attempts, even if an episode ends early. Training rejections are separated into disabled guards, later failed tests, and other failures. The environment records the failure stage while executing the action; this does not provide a mask to the unmasked policy. The mask covers only leading guards.

For guarded controller failures, the `step()` info contains `invalid_action_stage`: `disabled_guard`, `later_test`, `prefix`, or `later_control`. Other invalid actions may not have a stage. The existing `invalid_action_reason` remains unchanged.

The optional `--model stateful` comparison uses a second example whose guards compare the proposed value `a` with the observed initial state `x`. Training draws `x` with replacement from 21 evenly spaced values in `[-0.5, 0.5]`; evaluation draws from the 20 midpoints between them, so its initial `x` values are held out. Each seed creates separate, reproducible training and evaluation schedules shared by both agents. This comparison uses one-step episodes to keep starting states matched even when an action is rejected; it does not demonstrate longer-horizon behavior.

The optional `--model multistep --horizon 5` comparison uses guards based on `a` and `x`, with each successful branch updating `x` for the next decision. Both agents use the same seeded sequence of starting states by episode index, the same action-attempt budget, and identical evaluation starting states. Training may end episodes at different times, so agents can consume different numbers of starts and visit different states. Evaluation reports episode returns, rejection counts, and average episode length across the same number of episodes. Training bootstraps the critic at rollout-budget or environment truncation boundaries, but not at true termination or the configured episode horizon.

Each trained policy is evaluated twice, with the mask enabled and disabled, using the same evaluation starts. Per-seed `evaluation_modes` and seed summaries report all four training/evaluation combinations, including disabled-guard, later-test, and other rejection counts. The top-level evaluation metrics retain the matching training/evaluation mask mode. Evaluation uses deterministic actions; different choices may produce different later states. The mask is never passed to an unmasked evaluation policy, and environment-side validation remains active.

## Nested Choice Example

The [nested example](../../../test/input/guarded_choice_nested.kyx) proposes `a` before an outer choice. Outer branch 0 requires `a >= 0`, assigns `x := a`, and then contains an inner choice. Outer branch 1 requires `a < 0` and assigns `x := -1; y := 3`.

The inner choice tests the updated `x`: branch 0 requires `x >= 0.5` and sets `y := 1`; branch 1 requires `x < 0.5` and sets `y := 2`. With initial `x = 0` and `y = 0`, the intended behavior is:

| Proposed `a` | Outer mask | Selected outer branch | Inner mask | Result |
| --- | --- | --- | --- | --- |
| `0.75` | `[True, False]` | 0 | `[True, False]` | `x = 0.75, y = 1` |
| `0.25` | `[True, False]` | 0 | `[False, True]` | `x = 0.25, y = 2` |
| `-0.25` | `[False, True]` | 1 | Not applicable | `x = -1, y = 3` |

To preview the inner mask, the environment needs the proposed `a` and selected outer branch, and must evaluate the selected path up to the inner choice on temporary state. It must not change live state, including if preview fails. A failed prefix must be reported rather than producing an inner mask; the inactive inner choice in outer branch 1 needs no mask. The agent selects each enabled choice, and the final action is validated again during execution.

The initial nested action is a fixed `Dict`, for example `{'branch': 0, 'values': {'a': ...}, 'branch_0': {'branch': 1}}`. `branch` selects the outer alternative, and `branch_0.branch` selects the inner alternative under outer branch 0. The `branch_0` field is also required when outer branch 1 is selected; its selector must be in range but is ignored during execution.

`action_masks(values)` previews the outer choice. `action_masks(values, branch_path=(0,))` previews the inner choice under outer branch 0. A disabled outer selection, a path without an inner choice, invalid values, or a failing prefix is reported as an error. An outer alternative can contain one inner choice followed by assignments or tests. The mask evaluates only commands before that choice; commands after it run only when the final action is executed. Agent-provided values can now be assigned inside a branch. The top-level `values` holds shared prefix values; branch-local values go in `branch_i.values` and are required even when that branch is inactive. For an inner mask, pass shared values and that branch's local values together; for an outer mask, pass shared values only. An inactive branch's values are validated but never applied.

Nested repair is deferred: configuring `invalid_action_mode='repair'` for a nested guarded controller is an error. Existing simple guarded repair remains unchanged. See [Future Implementation](./future-implementation.md). The prototype adapter supports nested actions with a separate nested branch policy, and PPO uses learned inner branch heads for the same limited shape. `agent` mode still represents complete flattened paths.

## Example

The following is an eligible test-led chain:

```kyx
{
    ?(v + a*ep >= 0);
    ?safeConditionG(v, a);
}
++
{
    ?!(v + a*ep >= 0);
    ?safeConditionL(v, a);
}
```

In mask mode, after the agent proposes `a`, the environment uses the current state and that value to mask out alternatives whose first test fails. The agent chooses an enabled alternative, and the second test is checked as a safety condition. If an invalid selection still reaches the environment, it is penalized or repaired according to the configured mode.

## Acceptance Criteria

- `agent`, `guarded`, and `hybrid` produce the specified selectors and execution behavior.
- Omitting `control_choice_mode` uses `guarded`, including for eligible top-level choices.
- Explicit `agent` mode preserves agent-selected choice behavior.
- Masking is enabled by default and can be disabled independently for unmasked evaluation.
- Disabling masking does not disable final guard and safety validation or change the configured penalty or repair behavior.
- When masking is enabled, guard-dependent values are proposed before the branch is selected, and the agent receives a mask for the current state and those values without mutating the state.
- An agent that cannot consume the mask is not silently reported as protected by masking.
- A mask-aware agent can select any enabled alternative, including the sole enabled alternative, and is not asked to choose when none are enabled.
- The final action is validated even after masking; stale or ignored masks cannot bypass invalid-action handling.
- A passing guard mask does not bypass later safety tests.
- When several guards pass, the agent can select any enabled alternative.
- An alternative without a leading test is always enabled, including when another alternative's guard passes; later tests still execute normally.
- A disabled selection is penalized by default; repair mode chooses the first enabled alternative in source order.
- A single enabled alternative must still be selected by the agent.
- If no alternatives have leading tests, every alternative is enabled.
- No-enabled-path and test-evaluation failures are reported consistently.
