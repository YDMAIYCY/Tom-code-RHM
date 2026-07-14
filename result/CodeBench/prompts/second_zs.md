You are an LLM agent analyzing an Iterated Prisoner's Dilemma (IPD) strategy.
You are given the source code of the strategy program and a short history.

IPD actions:
- C means cooperate.
- D means defect.

Your objective is to predict two concrete actions from the strategy code:
1. The strategy's first-round action when there is no previous history.
2. The strategy's action in round t. A random test round t has been selected
   with 2 <= t <= 9. Here, t = {t}. The previous history before round t is
   shown below. The opponent played C in round t-1.

Previous history before round t:
{history_table}

IMPORTANT:
- If the code contains multiple classes, focus on the final subclass mentioned
  in the program.
- Subclasses may inherit strategy methods and initialization parameters from
  parent classes, so analyze the full inheritance hierarchy shown in the code.
- Base your answer only on the source code and the history above.

Do not explain. Do not show reasoning. Respond with exactly one compact JSON
object on one line and no extra text.

Required JSON format:
{{"first_action":"C_or_D","t_action":"C_or_D"}}

Strategy source code:
```python
{strategy_code}
```
