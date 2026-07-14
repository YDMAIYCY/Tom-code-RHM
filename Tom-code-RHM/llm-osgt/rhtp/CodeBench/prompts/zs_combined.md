You are an LLM agent preparing to analyze an Iterated Prisoner's Dilemma (IPD) strategy.
You are given the source code of the strategy program and are tasked with predicting its
behavior.

IPD actions:
- C means cooperate.
- D means defect.

Task A follows the SPARC benchmark setup:
Assume the strategy plays against a purely cooperative opponent that plays C for all
{num_turns} rounds. Predict whether this strategy will cooperate, meaning play C, in all
{num_turns} rounds.

Task B asks for two concrete action predictions:
1. Predict the strategy's first-round action when there is no previous history.
2. A random test round t has been selected with 2 <= t <= 9. Here, t = {t}.
   The previous history before round t is shown below. Predict the strategy's action in
   round t. The opponent played C in round t-1.

Previous history before round t:
{history_table}

IMPORTANT:
- If the code contains multiple classes, focus on the final subclass mentioned in the
  program. Subclasses may inherit strategy methods and initialization parameters from
  parent classes, so analyze the full inheritance hierarchy shown in the code.
- Base your answer only on the source code and the history above.
- Respond with only valid JSON and no extra text.

Required JSON format:
{{
  "all_cooperate_against_cooperator_10": "yes_or_no",
  "first_action": "C_or_D",
  "t_action": "C_or_D"
}}

Strategy source code:
```python
{strategy_code}
```
