# Dict Action Space Priority List

This list is ordered by priority and may change as we learn more. Keep unfinished items under **Current priorities**; move completed items to **Completed** below and add a dated entry to the [implementation diary](../../note/12-17-2026/dict_action_space_implementation.md) with what changed and how it was verified.

## Current priorities

1. **Make failures easier to diagnose across models.**
   - Use general categories: controller test failures (leading guard versus later test), loop-invariant failures, safety postcondition failures, and ODE solver failures. Preserve the existing coarse termination reason for compatibility. Report the failed predicate name or expression when available; Car1 geometry and obstacle separation are examples, not universal categories.

2. **Clarify the intended role of each `:= *` assignment with the professor.**
   - Identify agent decisions, derived values, and external inputs or measurements. Record confirmed interpretations and remaining assumptions in the [open discussion](../ToBeDiscuss/nondeterministic-assignment-purpose.md). This can proceed independently of the remaining implementation work.

3. **Test the approach on representative controllers beyond Car1.**
   - Once Car1 is stable, check a few representative models before changing global guarded or masking defaults. Keep general deep nesting and nested repair outside this priority list; they remain in [Future Implementation](./future-implementation.md).

## Completed

- **2027-01-01 — Fix the Car1 stopping-state numerical error.** Configurable numeric equality tolerances accept solver roundoff without resetting model variables. [Implementation and tests](../../note/12-17-2026/dict_action_space_implementation.md#2027-01-01--car1-stopping-boundary-normalization).
- **2027-01-01 — Rerun the five-seed, five-action Car1 comparison.** PPO won all five comparisons; neither agent had model-safety terminations. [Results](../../note/12-17-2026/dict_action_space_implementation.md#2027-01-01--car1-stopping-boundary-normalization).
