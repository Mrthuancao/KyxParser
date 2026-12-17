# Choice Resolution

This specification defines whether each `++` alternative is selected by the agent or resolved by the environment.

## Configuration

Expose `control_choice_mode` as an environment configuration setting:

| Mode | Behavior |
| --- | --- |
| `agent` | The agent selects every `++` alternative. This is the default and preserves current behavior. |
| `guarded` | At any nesting level, eligible test-led choice chains are resolved by the environment. Other choices remain agent-selected. |
| `hybrid` | The agent selects top-level alternatives. Eligible test-led choices nested inside the selected alternative are resolved by the environment. Other nested choices remain agent-selected. |

Unsupported mode values must produce a clear configuration error.

## Eligible Test-Led Choice Chains

A `++` chain is eligible for environment resolution when:

- Every alternative before the last begins with a test (`? condition;`).
- The last alternative either begins with a test or has no leading test and acts as an optional `else`.

The environment checks test-led alternatives in source order and follows the first one whose leading test passes. An untested final alternative is followed only when none of the earlier tests pass. If every alternative has a test and none passes, the choice has no enabled path.

A choice that does not match this structure remains agent-selected; the parser must not guess that it is an `if` chain. In particular, a non-final alternative without a leading test makes the chain ineligible for automatic resolution.

## Guard Semantics

- The test at the start of an alternative determines whether that alternative is eligible.
- Remaining tests and commands in the selected alternative execute normally.
- If a later test in the selected alternative fails, the environment does not try another alternative in the chain.
- If multiple leading tests pass, source order determines the selected path.
- If no path is enabled, report an invalid control-flow execution using the behavior in [Invalid Action Handling](./invalid-action-handling.md).

The environment-resolved choice is not represented by a `Discrete` action field. In `agent` mode, the same choice is represented as an agent-selectable discrete choice, and all relevant tests are still validated.

## Example

The following is an eligible test-led chain:

```kyx
{
    ?(v + a*ep >= 0);
    ?safeConditionG(v, a);
}
++
{
    ?!(v + a*ep >= 0);
    ?safeConditionL(v, a);
}
```

The environment evaluates the first test in each alternative. Since these tests are complementary, one selects the path. The second test is then checked as a guard for that selected path. The agent does not choose between these two alternatives in `guarded` or `hybrid` mode.

## Acceptance Criteria

- `agent`, `guarded`, and `hybrid` produce the specified selectors and execution behavior.
- `agent` remains the default.
- Eligible chains resolve deterministically in source order.
- Ineligible or unmatched choices do not silently become environment-selected.
- No-enabled-path and test-evaluation failures are reported consistently.
