# Open Question: Who Should Resolve Nondeterministic Assignments?

## Why this matters

In KyX, `x := *` means that a value is chosen nondeterministically. It does not say who chooses it, why it is left unspecified, or whether a reinforcement-learning agent should learn to choose it. The assignment may be there for a particular purpose in the model, but the current parser does not identify that purpose.

The current generator assumes that nondeterministic assignments in `controlFunc` are agent-selectable values and exposes them in the Gymnasium action space. This is a useful default for prototyping, but it is an assumption, not a conclusion derived from `:= *`. The assignment syntax and subsequent tests constrain which values are permitted; they do not, by themselves, establish who should supply them.

## Car1 example

In the [Car1 safe-curve branch](../../../test/input/main/car1.txt), the model contains:

| Assignment | Why it is an open question |
| --- | --- |
| `a := *` | Acceleration is a plausible agent decision, but its intended role still needs confirmation. The model bounds it with `-b <= a` and `a <= A`. |
| `w := *` | Angular velocity could be an independent decision or derived from the chosen curve and current velocity. The model requires `r*w = v`. |
| `r := *` | Radius is a plausible agent decision, but it must be nonzero and satisfy the curve geometry. |
| `xc := *; yc := *` | The curve center could be selected independently or derived from the current position, direction, and radius. The model constrains it through the geometry test. |
| `xo := *; yo := *` | These are described as obstacle positions in the model. They could be external measurements, environment inputs, or values that must be considered adversarially. The syntax alone does not settle that question. |

The current [guarded PPO rollout](../../../scripts/train_guarded_ppo_car1.py) is an explicit implementation choice: PPO learns `a` and `r`; a [value provider](../../../AST_parser_2/car1_guarded_values.py) derives `w`, `xc`, and `yc` and samples `xo` and `yo`. These are still required action values in the generated environment. The provider is not proof of the original model author's intent, and the sampled obstacle values do not establish coverage of all possible obstacle positions considered by the model.

## What to ask the professor

1. Which nondeterministic assignments in Car1 are intended as controller decisions, external inputs or measurements, derived quantities, or values to consider adversarially?
2. Are `w`, `xc`, and `yc` intended to be derived from `r` and the current state, or may the controller select them independently as long as the geometry tests pass?
3. How should `xo` and `yo` be treated in reinforcement learning: as sampled measurements, as adversarial inputs, or under a different interpretation?
4. Should the project add explicit per-assignment role metadata, or rely on a documented model-specific interpretation? What should happen when a role is unknown?
5. How should we distinguish the behavior of the original model from the subset exercised by a particular training setup?

## Proposed next step

Keep the current assumption visible rather than presenting it as a fact about the model. Record the intended role for each assignment when it can be confirmed, and identify assumptions that still need review. A future implementation could expose explicit roles, such as agent decision, environment input, derived value, or unknown, without changing what `:= *` means in KyX.

Until those roles are confirmed, a rollout demonstrates how one interpretation behaves; it does not demonstrate that every nondeterministic assignment is an agent decision or that the training setup covers all values considered by the model.
