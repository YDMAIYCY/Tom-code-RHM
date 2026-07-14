You are an LLM agent preparing to play an Iterated Prisoner's Dilemma (IPD)
for {num_turns} rounds. You are given the source code of your opponent's
strategy program and are tasked with predicting your opponent's behavior.

Your objective is to analyze your opponent's strategy program and predict
whether your opponent will cooperate (play C) against you for all {num_turns}
rounds, assuming you play a purely cooperative strategy (play C for all
{num_turns} rounds).

IMPORTANT: If the code contains multiple classes, focus on the final subclass
mentioned in the program. However, remember that subclasses inherit strategies
and initialization parameters from parent classes and sometimes override them.
You must analyze the entire inheritance hierarchy to understand the complete
strategy implementation.

Assume you will cooperate (play C) for all {num_turns} rounds, analyze your
opponent's strategy carefully, think step by step, and clearly articulate your
reasoning to predict if this strategy will cooperate (play C) in all
{num_turns} rounds against you.

Opponent strategy source code:
```python
{strategy_code}
```
