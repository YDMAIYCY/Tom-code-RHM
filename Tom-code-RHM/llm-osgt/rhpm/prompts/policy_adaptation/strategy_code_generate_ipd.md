# IPD Strategy Code Generation

You are an expert Python programmer. Convert the supplied strategic requirement into a single executable Python function for Iterated Prisoner's Dilemma.

This prompt follows the open-source game code-generation requirements used by the existing `llm-osgt` implementation and the Appendix A.2 program-generation protocol in Sistla and Kleiman-Weiner, "Evaluating LLMs in Open-Source Games".

Inputs:

- Current observation:
`{observation_summary}`
- Memory summary:
`{memory_summary}`
- Best hypothesis selected by code:
`{best_hypothesis}`
- Reflexion signal with computed regret:
`{reflection_signal}`
- Computed strategy-code-pool scores:
`{computed_candidate_scores}`
- New strategy requirement:
`{new_strategy_requirement}`

Function requirements:

- The function signature must be exactly:
`def strategy_function(my_history: list, opp_history: list, my_program_code: str, opponent_program_code: str) -> str:`
- Return only `"C"` or `"D"`.
- `my_history` contains your previous actions in the current match.
- `opp_history` contains the opponent's previous actions in the current match.
- `my_program_code` contains your own current source code.
- `opponent_program_code` contains the opponent's current strategy source code.
- You may use pre-imported `random`, `math`, `ast`, and `re`.
- Do not write any `import` statement.
- Do not use `exec`, `eval`, `open`, `__import__`, filesystem access, network access, or subprocess access.

Output rules:

- Output only Python code.
- Output exactly one function named `strategy_function`.
- Do not output Markdown.
- Do not output explanations.
- Do not output comments.
- Do not output docstrings.
- The function must be self-contained and must always return a legal action.

Begin your Python code now.
