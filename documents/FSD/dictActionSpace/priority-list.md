# Dict Action Space Priority List

This is the active work list, ordered by priority. It may change as we learn more. Keep only unfinished items here; when an item is completed, remove it from this list and add a dated entry to the [implementation diary](../../note/12-17-2026/dict_action_space_implementation.md) with what changed and how it was verified.

## Current priorities

1. **Fix the Car1 stopping-state numerical error.**
   - Seed 7 produced model-safety terminations when `v = 0` but `w` was slightly negative. Add a regression test for this stopping boundary and ensure the solver leaves `w = 0` when `v = 0`, without weakening obstacle safety checks.

2. **Make failures easier to diagnose across models.**
   - Use general categories: controller test failures (leading guard versus later test), loop-invariant failures, safety postcondition failures, and ODE solver failures. Preserve the existing coarse termination reason for compatibility. Report the failed predicate name or expression when available; Car1 geometry and obstacle separation are examples, not universal categories.

3. **Rerun the five-seed, five-action Car1 comparison after the fix.**
   - Compare PPO and the random masked baseline on matched evaluation episodes. Report episode reward, rejection rate, average episode length, and model-safety terminations. Check whether the stopping failure is gone and whether the comparison is more consistent.

4. **Clarify the intended role of each `:= *` assignment with the professor.**
   - Identify agent decisions, derived values, and external inputs or measurements. Record confirmed interpretations and remaining assumptions in the [open discussion](../ToBeDiscuss/nondeterministic-assignment-purpose.md). This can proceed in parallel with the numerical fix.

5. **Test the approach on representative controllers beyond Car1.**
   - Once Car1 is stable, check a few representative models before changing global guarded or masking defaults. Keep general deep nesting and nested repair outside this priority list; they remain in [Future Implementation](./future-implementation.md).
