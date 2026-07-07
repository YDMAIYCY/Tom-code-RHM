# ToM Hypothesis Refinement

You are the Theory of Mind module in RHPM-Code. The program has already compared predictions with the observed action and updated hypothesis values.

Computed by code:

- `r_k^m = +1` if the predicted action matched the observed action, otherwise `-1`.
- `V_{h_k}^{m+1} = V_{h_k}^m + alpha * (r_k^m - V_{h_k}^m)`.
- The validated/not-validated status is computed by comparing `V_{h_k}` with `V_thr`.

Do not recompute these values. Only refine the natural-language hypothesis text.

Inputs:

- Game: `{game_name}`
- Current observation:
`{observation_summary}`
- Top-k hypotheses with predictions:
`{top_hypotheses_with_predictions}`
- Actual other-agent action: `{actual_opponent_action}`
- Computed ToM updates:
`{computed_tom_updates}`

Output valid JSON only:

```json
{
  "refined_hypotheses": [
    {
      "hypothesis_id": "h_1",
      "keep": true,
      "refined_text": "Updated natural-language hypothesis.",
      "diagnosis": "Why the hypothesis should be kept, softened, or replaced."
    }
  ]
}
```
