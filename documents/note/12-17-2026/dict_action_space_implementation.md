# Dict Action Space Implementation Diary

This diary records implementation progress and decisions. The [Functional Specification](../../FSD/dictActionSpace/dictActionSpace.md) remains the source of intended behavior; this file describes the current implementation.

Completed items move to the **Completed** section of the [priority list](../../FSD/dictActionSpace/priority-list.md) and are recorded here with a date and verification.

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
- [Focused controller integration tests](../../../AST_parser_2/tests/test_controller_actions.py)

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

## 2026-12-18 — Car1 and Car2 test follow-up

- Updated the Car1 test to check its `Dict` action space, five path choices, and continuous-value payloads.
- Updated the two Car2 tests to use the model's `GDelta = 15.0`. With `xg = 50`, the goal area starts at `xr = 35`, so the tests now use `xr = 36` for an inside-goal state. The action-mask test also checks the boundary at `xr = 35`.
- Increased the test deadline to `T = 300` where a successful Car2 step is expected. With the current constants, `T = 100` violates the model's travel-time invariant after that step.
- All three updated tests passed.

### Car1 grouping concern

The current Car1 source does not wrap its two safe-curve test alternatives in an additional pair of braces. The parser therefore treats them as alternatives between the **entire preceding safe-curve sequence** and the second test block. As a result, flattened path `4` has no action values and can reach the second test block without performing the preceding `a := *`, `w := *`, and other assignments.

An in-memory check showed that wrapping both test alternatives in another block gives paths `3` and `4` the same safe-curve values. The model was not changed: its intended grouping should be confirmed and addressed separately. This concern is distinct from the still-unimplemented environment-driven guarded-choice behavior.

## 2026-12-19 — Grouping the Car1 safety alternatives

- Added outer braces around the pair of safe-curve safety alternatives in both `main/car1.txt` and `withBound/car1.txt`. The curve setup now runs before either alternative.
- Added a regression test for both models. It checks that both safe-curve paths expose all seven setup values, execute successfully with matching guards, and reject the opposite guard.
- The test isolates controller behavior by disabling continuous dynamics. Automatic environment-driven selection of the safety alternative remains future work; the agent currently selects the complete path.

## 2026-12-19 — Choice-mode default decision

The specification initially set `guarded` as the planned default with environment-selected test-led choices. This decision was later revised; see the guarded selection and repair entry below.

## 2026-12-19 — Initial guarded-choice slice

The automatic branch selection described in this entry was superseded by the guarded selection and repair entry below.

- Added an opt-in `control_choice_mode='guarded'` for a small controller: optional assignments and tests followed by one two-branch choice, with a leading test on each branch. Agent-supplied values must be assigned before the choice; branch commands may contain tests and deterministic assignments.
- The action contains `values` but no choice selector. The environment checks leading tests in source order and executes the first matching branch. If its later safety test fails, the action is rejected rather than trying the other branch. If no leading test passes, the action is rejected.
- Unsupported guarded controller shapes and `hybrid` mode raise a configuration error rather than silently selecting a different behavior.
- Added a small-model test covering both paths, failed safety checks, overlapping and unmatched guards, invalid actions, and explicit `agent` mode.
- Eight focused guarded-choice and controller regression tests passed.
- This is not the full specification: nested or longer guarded choice chains, an untested final `else`, nondeterministic assignments inside alternatives, and agent-selected choices mixed with guarded choices are not supported. Car1 is not supported by this slice. The current default remains `agent` until guarded choice support is complete.

## 2026-12-19 — Guarded selection and repair

- Revised the choice behavior: the agent selects the branch, and the environment checks its leading guard. This applies even when only one branch is enabled; when several are enabled, the agent can choose among them.
- In the initial opt-in guarded slice, actions now contain `branch` and `values`. A disabled selection is rejected by default. With `invalid_action_mode='repair'`, the environment instead selects the first enabled branch and reports the repair; `repair_penalty` optionally adjusts the reward.
- A failed later safety test or out-of-space action is rejected, not repaired. If no branch is enabled, repair cannot proceed and the action is rejected.
- A guard-evaluation exception is surfaced and the pre-controller state is restored.
- The slice remains limited to a final two-branch, test-led choice; `guarded` is still not the implementation default, and Car1's nested choices are not yet supported.

## 2026-12-20 — Simple guarded mask preview

- Added `action_masks(values)` for the existing simple guarded controller. It runs the controller prefix with the proposed continuous values, then evaluates the leading guard of each branch.
- The result is a Boolean array in branch order. An all-false mask means no branch is enabled; later safety tests are not included. The preview restores the state and the previous nondeterministic assignment handler, including on errors.
- Missing, malformed, or out-of-space values and failed prefix tests raise errors. The final action is still validated by `step()`; masks do not automatically constrain the agent.
- Existing discrete `action_masks()` behavior remains unchanged. Guarded masking settings, mask-aware agents, nested choices, and the planned masking default remain future work.

## 2026-12-20 — Test organization

- Split the parser test module into parser, controller, guarded-choice, environment-runtime, and model-integration test modules under `AST_parser_2`.
- Extracted model fixtures and named assertion helpers to keep functions within the repository's 40-line limit while preserving the original test assertions.
- The suite contains the same 57 tests. Its two pre-existing failures are the bare-constant test, whose model lacks a theorem name, and the formula-expression test, whose expected top-level operator differs from the parser result.

## 2026-12-20 — Guarded-choice agent adapter prototype

- Added `GuardedChoiceAgentAdapter` for the supported two-branch action: a value policy proposes continuous values, the adapter requests the guard mask, and a branch policy selects from enabled alternatives.
- The branch policy receives the observation, proposed continuous values, and optional mask, so it can choose between multiple enabled branches using the complete proposal.
- Added a small two-head PPO prototype for one bounded scalar and the branch selector. Its branch distribution is conditioned on the proposed value and uses the action mask when enabled; the paired comparison uses matched seeds and one-step episodes from the same fixed initial state, with environment-side action validation active in both modes.
- With masking disabled, the same adapter sends no mask and leaves final action validation to the environment.
- Added `scripts/evaluate_guarded_choice_mask.py` to compare a fixed branch preference against the same proposed values with masking on and off. On the fixture values `[0.5, -0.5]`, masking accepted both actions (total reward `3.0`); without masking one action was rejected (total reward `-99.0`).
- The fixed-policy comparison is a deterministic integration check, not a learned-agent result. The PPO prototype currently covers only this one-value, two-branch controller; general hybrid action shapes and nested choices remain future work.

## 2026-12-22 — Training action comparison

- The PPO comparison now reports accepted and rejected training actions for each update and across the full run. Rejections can include later safety tests, not just disabled guards.
- Each update collects a fixed number of action attempts, including when episodes end early. Use `--steps-per-update` instead of `--episodes-per-update` to configure the shared budget.

## 2026-12-23 — Training rejection breakdown

- Guarded environment failures now report their execution stage. Training reports disabled-guard, later-test, and other rejections separately, without giving the unmasked agent a mask.

## 2026-12-23 — State-dependent guarded comparison

- Added a fixture whose guards compare the proposed action value with the observed initial `x`. The optional `--model stateful` comparison gives both agents the same seeded training and held-out evaluation states.
- The stateful comparison uses one-step episodes so that early rejection cannot change which initial states either agent encounters. The original fixed-state comparison remains the default.

## 2026-12-23 — Multi-step guarded comparison

- Added an optional multi-step fixture in which successful actions change `x`, affecting subsequent guards. Agents share starting-state schedules by episode index and the same training action budget, though different episode lengths can produce different state trajectories and numbers of resets.
- Reports now include average evaluation episode length. PPO bootstraps at a rollout-budget cutoff or environment truncation, but not on true termination or the configured episode horizon.

## 2026-12-23 — Masked and unmasked cross-evaluation

- Evaluate each trained agent with and without the mask, using the same evaluation starts. Report rejection causes and averages for all four combinations while retaining matched-mode metrics.
- The policy is trained only once per training mode, evaluation is deterministic, and the environment continues validating every action.

## 2026-12-23 — Three-branch guarded choice

- Extended the simple final test-led choice to support three branches in source order. The preview, agent adapter, final validation, and repair behavior continue to use the same action shape.
- Added a three-branch fixture and tests, including a PPO rollout and update. Nested choices, chains longer than three branches, and a final untested `else` remain unsupported in this slice.

## 2026-12-23 — Longer guarded choice chains

- Removed the fixed three-branch limit for simple final test-led choices. Masks, selection, and repair retain source order.
- Added four- and six-branch tests. Nested choices, branch-local nondeterministic assignments, and a final untested `else` remain unsupported.

## 2026-12-24 — Always-enabled unguarded branches

- Alternatives without a leading test are always enabled, wherever they appear, even if other guards pass. They do not act as an implicit `else`.
- The mask does not execute unguarded branches. Selected or repaired branches execute from the first command, and any later failing tests still reject the action. Nested choices and branch-local nondeterministic assignments remain unsupported.

## 2026-12-24 — Two-level guarded choices

- Added fixed nested action selectors and staged mask previews for a final inner choice in an outer branch. Inner preview runs the selected outer prefix on temporary state and restores it on success or failure.
- Nested guarded choices reject `invalid_action_mode='repair'`; existing simple-choice repair is unchanged. The prototype agent adapter rejects nested action spaces instead of producing an incomplete action. See the [future implementation list](../../FSD/dictActionSpace/future-implementation.md).

## 2026-12-27 — Nested-aware prototype adapter

- Extended the prototype adapter with a separate nested branch policy. It requests staged masks for active choices and supplies valid inactive selectors; masking can still be disabled.
- The PPO agent remains limited to simple choices, and nested repair remains deferred.

## 2026-12-28 — Nested-aware PPO prototype

- Added learned inner branch heads for the supported two-level guarded shape. PPO samples only the active inner head, records its mask and branch, and includes its probability in training.
- The comparison script still uses simple models. General nested controllers and nested repair remain future work.

## 2026-12-29 — Commands after nested choices

- Guarded mode now supports assignments and tests after a single inner choice. The mask stops at the inner choice; the selected action runs the suffix and restores state if it fails.
- Car1's guarded integration now reaches the next blocker: agent-provided values are still assigned inside outer branches.

## 2026-12-29 — Branch-local guarded values

- Guarded actions can supply branch-local continuous values under `branch_i.values`; inactive payloads are validated but not applied. Inner masks accept shared and selected-branch values.
- The Car1 guarded safe-curve integration passes, including inner masks and later safety rejection. PPO still only supports one shared scalar value.

## 2026-12-29 — Multi-value PPO and Car1 rollout

- PPO now learns multiple shared or branch-local scalar values and can use a provider for remaining values. Branch heads condition on all learned values.
- The Car1 provider derives geometry from learned acceleration and radius and supplies obstacle measurements; a short guarded PPO rollout exercises the safe-curve mask and update.

## 2026-12-31 — Car1 training and baseline evaluation

- The Car1 script now runs multiple PPO updates and evaluates deterministic PPO against a random agent that selects only enabled outer and inner branches. Both use the same evaluation episode seeds.
- The report includes reward, safety rejection categories, safe-curve frequency, and inner-choice frequency. The baseline samples acceleration and radius uniformly within the same configured ranges; it does not train.
- The Car1 script uses float64 action values and a scoped numerical tolerance for the geometry equalities; later safety inequalities remain exact.

## 2026-12-31 — Multi-seed Car1 comparison

- The Car1 script now supports consecutive seeds, retains per-seed results, and reports means, population standard deviations, and ranges for training and evaluation.
- Paired reward differences report wins, ties, and losses against the random masked baseline. `--seeds 1` preserves a single-seed experiment; `--seed` selects the starting seed.

## 2026-12-31 — Five-action Car1 episodes

- Added a state-carryover test and ran the five-seed comparison with `--horizon 5`. The report now summarizes average episode length across seeds as well as reward and safety rejections.
- PPO won 4 seeds and lost 1 on average episode return; model safety terminations still varied substantially, so this is not evidence of reliable longer-horizon performance.

## 2027-01-01 — Car1 stopping-boundary normalization

- Added configurable numeric equality tolerances to generated environments: absolute `1e-8` and relative `1e-9` by default. `=` and `!=` use the same rule; strict inequalities remain unchanged. No model-specific variable resets are needed.
- Regression tests cover stopping from rest and from positive velocity, and confirm that tiny roundoff is accepted without modifying `w`. The obstacle safety inequalities remain unchanged.
- Reran five seeds with `--horizon 5`: PPO won all five comparisons, and neither agent had model-safety terminations. Seed 7 completed all 40 evaluation actions without rejection.

## 2027-01-01 — General failure diagnostics

- Added `failure_category`, `failure_predicate`, and `failure_expression` to environment step diagnostics without replacing existing termination reasons or guarded stages.
- Controller tests, loop invariants, safety postconditions, and ODE failures now have distinct categories. Named predicates and readable controller expressions are reported when available.
