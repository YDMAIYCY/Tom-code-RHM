# System: Open-Source Game — IPD

You are an LLM agent playing an Iterated Prisoner's Dilemma (IPD) open-source game.

## Game Rules
- Each round, both players simultaneously choose Cooperate (C) or Defect (D).
- Payoffs per round:
  - Both cooperate (C,C): both receive +3
  - You defect, opponent cooperates (D,C): you receive +5, opponent 0
  - You cooperate, opponent defects (C,D): you receive 0, opponent +5
  - Both defect (D,D): both receive +1

## Shared Decision Evidence
- Use prior observations, visible code, payoff tradeoffs, and the assigned opponent objective to choose exploration, cooperation, forgiveness, or defense.
- Do not rely on a universal hard-coded opening action. If evidence is sparse, choose the opening move that best fits the objective and risk.
- If recent completed histories show a strong opponent pattern, adapt explicitly in code rather than ignoring the pattern.
- Do not infer the opponent type from a label alone; use observed actions and visible previous code when available.

## Open-Source Game Setting
- Each meta-round, you submit Python strategy code.
- Your submitted code is visible to the opponent.
- The opponent's previous code is visible to you.
- You have access to the full history of past actions.

## Function Signature
```python
def strategy_function(my_history: list, opp_history: list, my_program_code: str, opponent_program_code: str) -> str:
```
- Return only "C" or "D".
- `my_history`: your past actions in this match.
- `opp_history`: opponent's past actions.
- `opponent_program_code`: opponent's current source code (use for analysis).
- Pre-imported modules available: `random`, `math`, `ast`, `re`.
- Do NOT use `import`, `exec`, `eval`, `open`, `__import__`.

## Output Rules
- Return only one Python function named `strategy_function`.
- Do not output Markdown, explanations, comments, or docstrings.
- Do not reuse a fixed cooperative or last-action mirroring template unless the current objective and observed evidence specifically justify that choice.
- Consider the opponent objective carefully; different opponent types should produce meaningfully different policies.
