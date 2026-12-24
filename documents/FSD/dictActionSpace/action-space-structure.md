# Action Space Structure

This specification describes how the parser maps a KyX control function to a Gymnasium action space.

## Space Types

- Each choice selected by the agent is represented by a `Discrete` selector.
- Each nondeterministic assignment (`x := *`) selected by the agent is represented by a `Box`.
- Nested agent decisions are represented by nested `Dict` spaces.
- Guarded choices retain a selector: the agent chooses an alternative and the environment checks any leading test. An alternative without a leading test is always enabled. When masking is enabled, the agent receives guard eligibility before making that choice.

See [Choice Resolution](./choice-resolution.md) for how the agent and environment divide control choices.

## Fixed `Dict` Shape

A Gymnasium `Dict` has a fixed set of keys. Therefore, the action contains the selector and payload fields for every agent-selectable branch, even though only one branch is active at a time.

- The agent sets the top-level branch selector.
- The environment reads the payload for that branch.
- Payloads for unselected branches are ignored and do not cause assignments or state changes.
- A mask calculation may inspect proposed values needed to evaluate guards, but must not apply assignments to the live state.
- Ignored payloads must still contain values valid for their declared spaces, so the complete action is valid according to `action_space.contains(action)`.
- A branch with no agent-selected values does not need a payload.

For example, the following is a conceptual action for the three-branch target controller:

```python
{
    "branch": 2,
    "stopped_direction": {
        "direction": 1,
        "radius": 4.0,
        "center_x": 2.0,
        "center_y": 3.0,
    },
    "safe_curve": {
        "acceleration": 0.5,
        "angular_velocity": 0.2,
        "radius": 10.0,
        "center_x": 5.0,
        "center_y": 3.0,
        "obstacle_x": 8.0,
        "obstacle_y": 4.0,
        "safety_branch": 0,
    },
}
```

Here, `branch == 2` selects the safe-curve branch. The `stopped_direction` payload is ignored during execution. The agent also selects `safety_branch`; in guarded handling the environment validates that selection against its leading test. When masking is enabled, guard-dependent values must be available before selecting `safety_branch`.

## Branch Mapping

The generator assigns stable branch identifiers and payload keys based on the control-function structure. Identifiers must be deterministic for a given parsed model so the same action always selects the same branch.

The action payload is translated into KyX assignments in source order. Only assignments belonging to the selected branch and any explicitly repaired selection are applied.

## Validation

Validate the action's structure (required keys, nesting, and value types) before interpreting it. A correctly structured action with a value outside its declared space is an invalid action and follows [Invalid Action Handling](./invalid-action-handling.md). After structural validation, check selected values against the relevant KyX tests; see [Bounds and Guard Validation](./bounds-and-guard-validation.md).

## Acceptance Criteria

- The generated space has a stable key structure and branch mapping.
- `action_space.contains(action)` succeeds for actions with valid values in every required key.
- Only the selected branch payload affects execution.
- Guarded choices provide a discrete selector even when only one alternative is enabled.
