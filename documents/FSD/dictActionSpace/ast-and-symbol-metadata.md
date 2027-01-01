# AST and Symbol Metadata

This specification describes the parser metadata needed to generate action spaces and initial states without confusing mutable variables with definitions.

## Control-Function AST

- Identify each nondeterministic assignment (`:= *`) and its assigned variable.
- Preserve test predicates and their position within each branch.
- Preserve branch and sequence nesting; do not flatten the control-function structure.
- Preserve enough source ordering to support [Choice Resolution](./choice-resolution.md).
- Keep complex guard predicates available for runtime validation even when they cannot define a `Box` range.

## Symbol Roles

Classify symbols by their declarations:

- A symbol declared in `ProgramVariables` is mutable state.
- A symbol declared in `Definitions` may be a constant, function, predicate, or hybrid program.
- Definitions are not automatically mutable state and should not become action or observation fields solely because they appear in an expression.
- A declared mutable variable may be included in initial-state sampling according to its metadata and the initial-state condition.

The current generator exposes nondeterministic assignments in `controlFunc` as agent-selectable values. This is an implementation assumption; the parser does not currently determine the intended role of each assignment. See [Who Should Resolve Nondeterministic Assignments?](../ToBeDiscuss/nondeterministic-assignment-purpose.md) for the open question and the Car1 example.

## Initial-State Predicate Classification

Classify initial-state constraints into categories that the initial-state generator can recognize or report:

- Equality
- Strict or inclusive inequality
- Conjunction or disjunction
- Negation
- Predicate call
- Unsupported or unevaluated constraint

Do not silently treat an unsupported initial-state predicate as satisfied.

## Acceptance Criteria

- The generated metadata distinguishes mutable variables from definitions and definition kinds.
- Initial-state sampling targets declared program variables and respects applicable sampling metadata.
- Predicate classification is preserved for initial-state generation and diagnostics.
