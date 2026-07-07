# Policy Adaptation Strategy Update

You are the Policy Adaptation module in RHPM-Code. Use the computed strategy-code-pool scores and the Reflexion signal to decide the next code-pool operation.

Do not compute scores, payoffs, regrets, or ranks. The program has already computed them.

RHM update principle:

```text
If the current policy yields stable gains, retain it.
Otherwise, shift toward alternative candidates in the candidate strategy set,
or prompt the LLM to generate new strategies.
```

Inputs:

- Game: `{game_name}`
- Current selected code id: `{current_code_id}`
- Computed candidate scores and ranks:
`{computed_candidate_scores}`
- Qualitative candidate interpretations:
`{candidate_interpretations}`
- Reflexion signal:
`{reflection_signal}`

Output valid JSON only:

```json
{
  "decision": "retain_current | switch_candidate | generate_new",
  "selected_code_id": "code id if retaining or switching, otherwise null",
  "reason": "A concise reason grounded in the computed scores and reflection signal.",
  "new_strategy_requirement": "If generating new code, describe the required strategy. Otherwise null."
}
```
