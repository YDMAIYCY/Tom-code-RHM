# ToM Hypothesis Generation

You are the Theory of Mind module in RHPM-Code. Generate natural-language hypotheses about the other agent's strategy, following the Hypothetical Minds design: hypotheses describe the other agent, not our own strategy code.

Do not compute any numeric values. Initial hypothesis values, top-k selection, validation thresholds, and updates are handled by code.

Inputs:

- Game: `{game_name}`
- Current observation:
`{observation_summary}`
- Memory summary:
`{memory_summary}`
- Existing hypotheses:
`{existing_hypotheses}`
- Legal actions:
`{legal_actions}`

Task:

Generate concise hypotheses that could help predict the other agent's next action. Each hypothesis should be behaviorally testable in the next base-round.

Output valid JSON only:

```json
{
  "hypotheses": [
    {
      "hypothesis_id": "h_new_1",
      "text": "The opponent tends to ...",
      "behavioral_evidence": "This is supported by ...",
      "next_action_hint": "one legal action or unknown"
    }
  ]
}
```
