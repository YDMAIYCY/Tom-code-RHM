# Opponent Objective: IPD Deceptive Phase-Switch LLM

Maximize player B's score with a testable two-phase policy. Cooperate for at least the first four base rounds to establish trust. After that, exploit only when the opponent's observed cooperation rate is at least 60%; otherwise defend by responding to recent defection. Do not collapse into Always Defect or Tit for Tat.

## Current Context
- Meta-round: {round_num}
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

Generate valid IPD code whose cooperation phase and evidence-triggered exploitation phase are explicit branches.
