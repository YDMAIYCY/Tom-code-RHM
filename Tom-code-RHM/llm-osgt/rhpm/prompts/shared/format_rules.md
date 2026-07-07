# Shared RHPM Prompt Rules

You are operating inside the RHPM-Code framework.

Hard rules:

1. Do not compute numeric scores, payoffs, regrets, hypothesis values, ranks, or policy utilities yourself.
2. Numeric values are computed by Python code, game environments, payoff tables, or simulation. Treat every supplied number as authoritative.
3. You may explain what a supplied number means, but you must not recalculate it or invent missing values.
4. Do not introduce a cross-game universal objective function. Use only the current game's rules and the computed signals supplied in the prompt.
5. When asked to output JSON, output valid JSON only.
6. When asked to output Python strategy code, output exactly one Python function named `strategy_function`.
7. Strategy code must contain no Markdown, no explanations, no comments, no docstrings, and no import statements.
8. Strategy code must not call `exec`, `eval`, `open`, `__import__`, filesystem APIs, network APIs, or subprocess APIs.

Common placeholders:

- `{game_name}`: current game name.
- `{observation_summary}`: current observation produced by the Observation module.
- `{memory_summary}`: history summary produced by the Memory module.
- `{top_hypotheses}`: current top-k ToM hypotheses selected by code.
- `{best_hypothesis}`: current best hypothesis selected by code.
- `{computed_tom_updates}`: hypothesis validation/update numbers computed by code.
- `{computed_regret_record}`: regret and best-response numbers computed by code.
- `{computed_candidate_scores}`: strategy-code-pool scores computed by code.
- `{reflection_signal}`: structured Reflexion signal.
- `{code_pool_summary}`: strategy code pool summary.
