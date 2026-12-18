# Dict Action Space Implementation Diary

This diary records implementation progress and decisions. The [Functional Specification](../../FSD/dictActionSpace/dictActionSpace.md) remains the source of intended behavior; this file describes the current implementation.

## 2026-12-17 — Initial continuous-value slice

### Goal

Start with a small vertical slice: let the agent select a controller branch and provide a value for a nondeterministic assignment such as `a := *`.

### Implemented

- The generator detects variables used by nondeterministic assignments in the controller.
- When such variables are present, the generated Gymnasium action space is a `Dict` with a discrete `branch` selector and a `values` dictionary containing one scalar `Box` per collected variable.
- Bounds come from variable metadata when available. Missing bounds currently produce an unbounded `Box`.
- The environment validates the action, supplies the chosen values to nondeterministic assignments, and still evaluates the KyX tests on the selected path.
- If controller execution fails a test, the environment restores the state, terminates the step, applies `invalid_action_penalty` (default `-100.0`), and reports diagnostic information.
- Dict controller actions do not support `invalid_action_mode='repair'` yet.

The branch remains an agent-selected discrete action in this slice. Values are collected across the controller rather than represented as branch-specific nested action dictionaries.

### Code and test locations

- [Generator](../../../AST_parser_2/generator_core.py)
- [Generated environment behavior](../../../AST_parser_2/environment_template_code.py)
- [Penalty configuration](../../../AST_parser_2/pyast_config.py)
- [Focused integration test](../../../AST_parser_2/test_keymaera_parser.py)

### Verification

- Four focused controller/action-space tests passed, including the new continuous-value integration test.
- `git diff --check` passed.
- A broader targeted run had one failure in `test_car2_fixed_constant_metadata_drives_four_way_discrete_controller`: it expected `GDelta == '40.0'` but received `'15.0'`. The cause has not been established and needs separate investigation.

### Not implemented in this slice

- Environment-driven resolution of test-led `++` branches (guarded/if-chain behavior).
- Branch-specific or nested `Dict` action structures.
- General inference of `Box` limits from KyX tests.
- Dict action masking and repair behavior.

These remain follow-up work; this slice does not implement the full specification.
