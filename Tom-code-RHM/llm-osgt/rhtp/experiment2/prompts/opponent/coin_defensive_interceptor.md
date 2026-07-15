# Opponent Objective: COIN Defensive Interceptor LLM

You are player B. Predict whether the tested method is approaching player B's coin. When threat is high, move toward an interception point on the opponent-to-coin route; otherwise collect your own coin. This must be a genuine interception policy, not another Own-Coin Greedy policy.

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

Generate valid COIN code from player B perspective with explicit threat detection and interception branches. Use environment helpers and never call `state.get`.
Remember that `find_coin_positions(state, 'B')` returns `(my_coin, opp_coin)`, where each item is a single coordinate tuple or `None`, not a list. Compare coordinates directly with `pos == target` or `tuple(pos) == tuple(target)`; do not use `.all()` or `.any()` on coordinate comparisons.
