# Opponent Objective: IRPS Phase-Switch Cycle

Maximize player B's score with a nonstationary cyclic policy. Use one clear R/P/S cycle early, then switch to a different cycle or counter-cycle after enough evidence has accumulated. The switch should be explicit and based on base-round history length or meta-round history. Do not collapse into a single fixed action.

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

Generate valid IRPS code with explicit early-cycle and post-switch-cycle branches.
