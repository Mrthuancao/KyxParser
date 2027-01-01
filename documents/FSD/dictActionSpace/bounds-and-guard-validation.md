# Bounds and Guard Validation

This specification separates action-space ranges from KyX runtime guards.

## Sources for `Box` Bounds

For a nondeterministic assignment such as `a := *`, construct its `Box` range using this precedence:

1. **Variable metadata:** `@var: bound=[min:max]` is authoritative when present.
2. **Simple guard bounds:** If metadata is absent, use direct inclusive lower and upper comparisons on the assigned variable, such as `low <= a & a <= high`.
3. **Fallback range:** If neither source provides bounds, use a developer-configured fallback. If no fallback is configured, use an unbounded range.

Metadata bounds are also used for initial-state sampling. Bounds must resolve to numeric values when the Gymnasium space is created; unresolved or invalid bounds must produce a clear error.

Metadata bounds take precedence when constructing the `Box`; do not merge or intersect them automatically with guard-derived bounds.

Bounds used to construct a `Box` must be fixed numeric values when the action space is created. State-dependent bounds are not converted into dynamic `Box` limits in this version; keep their predicates as runtime guards.

## Current Scope and Future Work

The initial implementation derives `Box` bounds only from simple, direct inclusive comparisons. It does not convert these into `Box` bounds:

- Disjunctions or negated conditions
- Function-call constraints
- Constraints relating multiple variables
- Other complex predicates

Preserve these predicates in the AST and keep them available for runtime validation. Supporting more general constraint-to-bound conversion is future work.

## Runtime Guard Checks

`Box` membership alone does not determine whether an action is valid. The environment must evaluate all applicable KyX tests for the selected path before executing its assignments.

- A value inside the `Box` may still fail a KyX test.
- Metadata defines the action range but does not replace or disable runtime tests.
- If a metadata range and guard constraints leave no valid action, the model author must correct the model. The generator does not reconcile the contradiction.
- Strict comparisons remain runtime checks; Gymnasium `Box` ranges are inclusive.
- Guards that cannot be evaluated safely must not be treated as passing.

Numeric equality (`=`) and inequality (`!=`) use configurable tolerances: `comparison_abs_tolerance` defaults to `1e-8` and `comparison_rel_tolerance` to `1e-9`. Set both to `0` for strict equality. Other comparisons (`<`, `<=`, `>`, `>=`) remain exact; obstacle safety inequalities are not relaxed. The same comparison behavior is used for controller tests and generated model predicates.

Invalid actions follow [Invalid Action Handling](./invalid-action-handling.md).

## Initial-State Constraints and Symbols

Initial-state constraints are distinct from action guards. The parser should classify initial-state predicates as equality, inequality, logical combination, negation, predicate call, or unsupported constraint so the initial-state generator can handle or report them explicitly.

Track symbol roles:

- `ProgramVariables` are mutable state variables and may be sampled for initial states.
- `Definitions` may declare constants, functions, predicates, or hybrid programs; they are not all mutable state.
- Do not create state or action fields for definitions unless the model explicitly declares a corresponding program variable.

## Acceptance Criteria

- Metadata bounds determine `Box` ranges when supplied.
- Simple guard bounds are used only when metadata bounds are absent.
- Runtime checks still evaluate the full applicable KyX tests.
- Complex predicates are preserved and are not silently converted into approximate ranges.
- Initial-state metadata sampling and action-time guard validation remain distinct behaviors.
