# Future Implementation

## Nested-choice repair

Repair for nested guarded choices is deferred. If repair changes an outer choice, an inner selector that was previously inactive may become active without representing the agent's intended decision.

The initial nested implementation rejects `invalid_action_mode='repair'` with a clear configuration error. Existing repair behavior for simple guarded choices remains available. A future design must specify how the agent intentionally supplies or confirms any newly active nested choice before repair is allowed.

## General nested controllers

The first nested slice covers one inner choice at the end of an outer alternative, with agent-provided values assigned before the outer choice. Deeper nesting, subsequent commands after an inner choice, and branch-local nondeterministic assignments remain future work.

## Nested-aware PPO agent

Extend the PPO agent to request nested masks and provide the complete nested action. The prototype adapter supports this action shape with a separate nested branch policy; the PPO agent still rejects it.
