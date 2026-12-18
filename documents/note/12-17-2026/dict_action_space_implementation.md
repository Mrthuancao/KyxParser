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

## 2026-12-18 — Branch-specific values

### Goal

Give each complete controller path its own values, so the environment uses only the values belonging to the selected path.

### What changed

- The generator collects nondeterministic assignment names separately for each complete path. A path includes assignments before and after choices as well as assignments inside the chosen branches.
- Actions now use a fixed dictionary with a `branch` selector and a payload for each path that needs values. For example:

  ```python
  {
      "branch": 1,
      "branch_0": {"a": 0.5},
      "branch_1": {"b": 0.75},
  }
  ```

- In this example, the environment uses `b` and ignores `a` when running path 1. Both payloads must still have valid shapes and values within their declared spaces.
- Paths with no nondeterministic assignments do not get a payload. If a variable is assigned nondeterministically more than once on one path, its payload currently supplies the same value each time.
- This changes the initial action format: callers must use `branch_0`, `branch_1`, and so on instead of the former shared `values` dictionary.

### Verification and investigation

- Seven focused controller and action-space tests passed. They cover selected and unselected payloads, combinations of sequential choices, shared assignments, bounds, guard failures, and a path with no continuous values.
- The `GDelta` mismatch predates the initial Dict-action commit: the fixture specifies `15.0`, but the test expects `40.0`. It was not changed in this slice.
- Two additional existing tests also fail on the committed baseline: the car2 action-mask test has an unexpected mask, and the car1 test expects a discrete space where the environment produces a Dict. These need separate investigation.

### Remaining work

Branch numbers currently represent **complete flattened paths**, including combinations of nested choices; they are not yet the nested selectors described in the specification. Environment-driven guarded choices, Dict action masking and repair, and general inference of bounds from KyX tests also remain unimplemented.
