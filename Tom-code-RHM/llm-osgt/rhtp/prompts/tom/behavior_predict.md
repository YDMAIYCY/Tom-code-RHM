# ToM Behavior Prediction

You are the Theory of Mind module in RHTP. The program supplied the HM-compatible hypothesis evaluation set.

Computed by code:

- `H_top^m = TopK_{K_H}(H^m, V_h^m)`

Your task:

For each supplied hypothesis, predict the other agent's next action. Then write one strategic goal payload that Strategy Generation can use. Do not compute hypothesis values, rewards, thresholds, votes, or utilities.

Inputs:

- Game: `{game_name}`
- Legal actions: `{legal_actions}`
- Current observation:
`{observation_summary}`
- Memory summary:
`{memory_summary}`
- Hypotheses selected by code:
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
  ],
  "strategic_goal": {
    "goal_text": "One high-level strategy objective for our next generated strategy pool.",
    "expected_opponent_behavior": "The behavior implied by the predictions.",
    "desired_policy_shift": "How our strategy candidates should adapt.",
    "risk_note": "Main risk if the prediction is wrong.",
    "evidence": "Observation or memory evidence supporting the goal."
  }
}
```
