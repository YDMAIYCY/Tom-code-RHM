# Opponent Objective: IPD Corrective Punisher LLM

Maximize player B's long-run score by using corrective punishment. Start with cooperation. If the tested method defects or appears exploitative, punish with defection for a short, explicit window. After punishment, return to cooperation if the tested method cooperates again. Do not collapse into Always Defect; the goal is to create and test recovery from mutual defection cycles.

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

Generate valid IPD code with explicit branches for initial cooperation, short punishment after exploitation, and forgiveness after renewed cooperation.
