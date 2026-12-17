# PyAST Improvement Todos

## Initial-State Constraint Classification

Divide initial-state constraints into explicitly classified categories for sampling and validation:

- Equality
- Strict inequality
- Inclusive inequality
- Conjunction
- Disjunction
- Negation
- Predicate call
- Quantified constraint
- Unsupported constraint

The initial-state generator must use the appropriate strategy for each category instead of treating every predicate as an opaque expression.

## Symbol Role Tracking

Add symbol-role metadata to the AST model:

- `constant`: declared in `Definitions` or explicitly marked as constant
- `mutable`: declared in `ProgramVariables`
- `function`: a function definition with arguments
- `predicate`: a Boolean predicate definition
- `hybrid_program`: a named hybrid-program definition

This distinction is required before generating observation, action, and initial-state configuration so that constants are not incorrectly sampled as mutable variables.