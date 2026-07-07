# Reflexion Signal Interpretation

You are the Reflexion module in RHPM-Code. The regret calculation has already been performed by Python code.

Computed by code:

- `a_i* = argmax_{a_i in A_i} u_i(a_i, a_-i)`
- `Regret_i(a_i, a_-i) = u_i(a_i*, a_-i) - u_i(a_i, a_-i)`

Do not recompute payoffs, best responses, or regret. Interpret the supplied computed record and write a structured reflection signal for Policy Adaptation.

Inputs:

- Game: `{game_name}`
- Current observation:
`{observation_summary}`
- Memory summary:
`{memory_summary}`
- Best hypothesis selected by code:
`{best_hypothesis}`
- Computed regret record:
`{computed_regret_record}`
- Previous strategy code summary:
`{previous_code_summary}`

Output valid JSON only:

```json
{
  "decision_diagnosis": "What the computed regret implies about the previous action.",
  "prediction_diagnosis": "Whether the ToM prediction appears compatible with the observed action.",
  "code_diagnosis": "Whether the previous strategy code appears reliable or problematic.",
  "adaptation_note": "A short instruction for Policy Adaptation using the computed signals."
}
```
