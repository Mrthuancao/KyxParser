# Functional Specification: Dictionary Action Space Support

## 1. Purpose

Extend the KyX parser and Gymnasium environment generator to represent control functions that combine discrete choices, continuous assignments, and nested control flow. The generated action space should let an agent select actions while preserving and validating the KyX branch structure.

## 2. Current Behavior and Problem

Before the initial Dict-action implementation, the Gymnasium parser supported discrete control choices represented with `++`, including nested control functions, but not continuous values selected through nondeterministic assignments such as `a := *`.

Without continuous action support, the agent cannot directly choose values for parameters such as acceleration, angular velocity, or curve coordinates.

## 3. Proposed Capability

The target capability combines:

- `Discrete` spaces for choices assigned to the agent.
- `Box` spaces for continuous nondeterministic assignments.
- Nested `Dict` spaces for branch-specific and nested actions.
- Configurable selection behavior for `++` choices.
- Guard-based branch masks, enabled by default for agents that support masked selection and configurable for unmasked evaluation.
- Runtime validation of the selected path against KyX tests.
- Configurable penalty and diagnostics when an action is invalid.

The detailed requirements are in:

1. [Action Space Structure](./action-space-structure.md)
2. [Choice Resolution](./choice-resolution.md)
3. [Bounds and Guard Validation](./bounds-and-guard-validation.md)
4. [Invalid Action Handling](./invalid-action-handling.md)
5. [AST and Symbol Metadata](./ast-and-symbol-metadata.md)

Open discussion: [Who Should Resolve Nondeterministic Assignments?](../ToBeDiscuss/nondeterministic-assignment-purpose.md) documents the current agent-selection assumption and the questions to raise with the professor.

## 4. Cross-Cutting Defaults

- `control_choice_mode` is planned to default to `guarded`: the agent selects alternatives and the environment checks any leading tests. Alternatives without a leading test are always enabled. The current implementation still defaults to `agent`.
- Masking is planned as a separate setting, enabled by default and independently disableable for unmasked evaluation. The agent proposes guard-dependent values and uses the resulting mask before selecting a branch; the environment still validates the final action.
- For guarded choices, `invalid_action_mode` defaults to `penalize`; developers may select `repair` to replace a disabled selection with the first enabled alternative.
- Variable metadata bounds are authoritative when constructing a continuous `Box`; KyX tests are still checked at runtime.
- Invalid semantic actions that are not repaired terminate the episode. `invalid_action_penalty` defaults to `-100.0` and is configurable.
- Repairs occur only when configured and are reported in `info`.

## 5. Scope and Limitations

### In scope

- Preserve nested control-function structure.
- Generate Gymnasium action spaces for discrete and continuous choices.
- Resolve choice chains, including alternatives without leading tests, according to `control_choice_mode`.
- Provide guard-based branch masks for mask-aware agents, without mutating the live state.
- Validate selected actions against applicable KyX tests.
- Track symbol roles and classify initial-state predicates for sampling and diagnostics.

### Out of scope for the initial implementation

- Converting arbitrary complex predicates into `Box` bounds. Complex guards remain available for runtime validation; broader constraint-to-bound conversion is future work.
- Directly masking continuous action values. The planned mask identifies enabled discrete branches for proposed continuous values; it does not guarantee those values satisfy later safety tests.

A mask preview and prototype mask-aware agents are implemented for simple guarded controllers with two or more branches, with or without leading tests. A limited two-level nested choice has a staged mask API, prototype adapter support, and PPO inner-branch learning. General mask-aware integration and the planned default setting are not implemented yet. Final actions still use the termination, penalty, or configured repair behavior in [Invalid Action Handling](./invalid-action-handling.md).

## 6. Next Priority: Car1 Nested Safe-Curve Choice

**Highest priority:** get the nested PPO agent working on the safe-curve choice in the [Car1 model](../../../test/input/main/car1.txt). The target is the inner choice under the outer branch that selects a new safe curve: `v + a*ep >= 0` versus its negation. Guarded mode and the nested PPO prototype now support this target; longer training and evaluation remain separate from the short rollout.

Work in this order:

1. Add a Car1 integration test for guarded mode that checks the safe-curve branch exposes its inner choice and that the guards select the expected alternative.
2. Support branch-local continuous assignments in guarded mode. Implemented: Car1's safe-curve values are supplied in `branch_2.values`; only the selected branch's values are applied.
3. Connect PPO to the Car1 values (`a`, `w`, `r`, `xc`, `yc`, `xo`, and `yo`). PPO now learns `a` and `r`; the Car1 guarded value provider derives `w`, `xc`, and `yc` and supplies obstacle measurements `xo` and `yo`. Run `python scripts/train_guarded_ppo_car1.py --steps 8 --seed 3` for a short rollout and update. The existing [Car1 training wrapper](../../../scripts/train_ppo_car1.py) is the reference for the geometry.

The first milestone is that PPO can select between Car1's two safe-curve alternatives. Keep general nested controllers, nested repair, and the global masking default behind this priority. See [Future Implementation](./future-implementation.md) for the remaining work.

The [priority list](./priority-list.md) is the current ordered backlog. It may change; completed items move to its **Completed** section and are recorded in the implementation diary.

## 7. Verification Summary

Test discrete-only behavior for regressions, continuous bounds and metadata precedence, nested action construction, all `control_choice_mode` settings, default masking and explicitly unmasked evaluation, mask generation and mask-aware selection, valid and invalid guard paths, invalid-action configuration and diagnostics, and initial-state symbol and predicate handling. Exercise the implementation against six representative control functions from the main input set.

## 8. Implementation Diary

The specification describes the intended behavior. For a dated record of what has been implemented, verification results, and remaining gaps, see the [Dict Action Space implementation diary](../../note/12-17-2026/dict_action_space_implementation.md). Deferred work is listed in [Future Implementation](./future-implementation.md).

