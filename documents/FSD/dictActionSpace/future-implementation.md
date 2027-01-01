# Future Implementation

The [active priority list](./priority-list.md) is the current ordered backlog. This file records deferred work and earlier milestones.

## Car1 nested safe-curve milestone

Get the nested PPO agent working on the safe-curve branch in [Car1](../../../test/input/main/car1.txt). Start with a guarded-mode integration test for its two inner alternatives, then support branch-local continuous assignments and connect PPO to Car1's values. The existing [Car1 training wrapper](../../../scripts/train_ppo_car1.py) derives dependent geometry and is a reference for this work. The first milestone is selecting between the two safe-curve alternatives; general nested-controller support is not required to reach it. See [the priority section](./dictActionSpace.md#6-next-priority-car1-nested-safe-curve-choice).

The guarded integration test passes. Guarded mode accepts commands after inner choices and branch-local agent values. PPO now learns Car1's `a` and `r`; a value provider supplies the other branch-local values.

## Lower priority: Nested-choice repair

Repair for nested guarded choices is deferred. If repair changes an outer choice, an inner selector that was previously inactive may become active without representing the agent's intended decision.

The initial nested implementation rejects `invalid_action_mode='repair'` with a clear configuration error. Existing repair behavior for simple guarded choices remains available. A future design must specify how the agent intentionally supplies or confirms any newly active nested choice before repair is allowed.

## Lower priority: General nested controllers

The current nested slice covers one inner choice per outer alternative, followed by assignments or tests if needed. Shared prefix values and branch-local nondeterministic assignments are supported; a variable cannot currently be assigned nondeterministically both in the prefix and inside a branch. Broader support for deeper nesting remains future work.
