# Future Implementation

## Highest priority: Car1 nested safe-curve choice

Get the nested PPO agent working on the safe-curve branch in [Car1](../../../test/input/main/car1.txt). Start with a guarded-mode integration test for its two inner alternatives, then support branch-local continuous assignments and connect PPO to Car1's values. The existing [Car1 training wrapper](../../../scripts/train_ppo_car1.py) derives dependent geometry and is a reference for this work. The first milestone is selecting between the two safe-curve alternatives; general nested-controller support is not required to reach it. See [the priority section](./dictActionSpace.md#6-next-priority-car1-nested-safe-curve-choice).

The integration test is in place and currently marked as an expected failure: guarded setup rejects the stopped branch's choice because it appears before later commands.

## Lower priority: Nested-choice repair

Repair for nested guarded choices is deferred. If repair changes an outer choice, an inner selector that was previously inactive may become active without representing the agent's intended decision.

The initial nested implementation rejects `invalid_action_mode='repair'` with a clear configuration error. Existing repair behavior for simple guarded choices remains available. A future design must specify how the agent intentionally supplies or confirms any newly active nested choice before repair is allowed.

## Lower priority: General nested controllers

The first nested slice covers one inner choice at the end of an outer alternative, with agent-provided values assigned before the outer choice. Broader support for deeper nesting and commands after an inner choice remains future work. Branch-local nondeterministic assignments are a priority for Car1 as described above; general support beyond that milestone remains separate.
