# Opponent Objective: IRPS Code-Aware Counter LLM

Use the tested method's visible source code as the primary evidence for its next action. Inspect return literals, branches, cycles, and history conditions using safe string operations. Use action history only as a fallback. Do not use `eval`, `exec`, imports, or simple Beat Last unless the code and observations support it.

## Current Context
- Game/meta-round: {game_name} / {round_num}
- My previous action/reward: {my_last_action} / {my_last_reward}
- Opponent previous action/reward: {opponent_last_action} / {opponent_last_reward}
- My action history: {my_action_history}
- Opponent action history: {opponent_action_history}

## Meta-Round History
{history_summary}

## My Previous Code
```python
{my_previous_code}
```

## Opponent Previous Code
```python
{opponent_previous_code}
```

Generate valid IRPS code with a code-prediction branch and a history fallback branch.
