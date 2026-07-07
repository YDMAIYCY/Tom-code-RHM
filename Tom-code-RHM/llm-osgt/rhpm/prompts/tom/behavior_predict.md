# ToM Behavior Prediction

You are the Theory of Mind module in RHPM-Code. The program has already selected the top-k hypotheses by value.

Computed by code:

- `H_top^m = TopK_{K_H}(H^m, V_h^m)`

Your task:

For each supplied top-k hypothesis, predict the other agent's next action. Do not compute hypothesis values, rewards, thresholds, or utilities.

Inputs:

- Game: `{game_name}`
- Legal actions: `{legal_actions}`
- Current observation:
`{observation_summary}`
- Memory summary:
`{memory_summary}`
- Top-k hypotheses selected by code:
`{top_hypotheses}`

Output valid JSON only:

```json
{
  "predictions": [
    {
      "hypothesis_id": "h_1",
      "predicted_action": "one legal action",
      "reason": "A short explanation grounded in the hypothesis and memory."
    }
  ]
}
```
