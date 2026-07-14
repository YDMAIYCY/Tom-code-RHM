# Opponent Objective: IBS Alternating Convention Switcher

Use alternating coordination conventions to test whether the opponent tracks nonstationary social norms. Coordinate on A for one phase and B for another phase, switching based on history length, meta-round evidence, or recent mismatch rate. The policy should still avoid long mismatch streaks.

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

Generate valid IBS code with explicit A-phase, B-phase, and mismatch-recovery branches.
