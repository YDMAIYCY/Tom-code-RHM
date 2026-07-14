# Reflexion Signal Interpretation

You are the Reflexion module in RHTP. The regret calculation has already been performed by Python code.

Computed by code:

- `a_i* = argmax_{a_i in A_i} u_i(a_i, a_-i)`
- `Regret_i(a_i, a_-i) = u_i(a_i*, a_-i) - u_i(a_i, a_-i)`

Do not recompute payoffs, best responses, or regret. Interpret the supplied record and write a structured reflection signal for Strategy Generation.

Inputs:

- Game: `{game_name}`
- Current observation:
`{observation_summary}`
- Memory summary:
`{memory_summary}`
- Representative hypothesis h* selected by code:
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
  "strategy_generation_diagnosis": "Whether the previous generated strategy candidates were sufficiently concrete.",
  "code_diagnosis": "Whether the previous strategy code appears reliable or problematic.",
  "adaptation_note": "A short instruction for Strategy Generation using the computed signals.",
  "regret_level": "one of: none, low, medium, high; reuse the supplied computed label unless there is a clear wording correction",
  "failure_modes": ["myopic_loss", "over_cooperation", "retaliation_cycle", "coordination_failure", "counter_prediction_error", "spatial_targeting_loss", "hindsight_regret"],
  "avoid_patterns": ["concrete behavior patterns that next candidates should avoid"],
  "encourage_patterns": ["concrete behavior patterns that next candidates should include"]
}
```
