Method: {method_name}

Game: {game_name}
Opponent: {opponent_name}
Round: {meta_round}/{total_meta_rounds}
Legal actions: {legal_actions}
Objective: {objective}
{shared_control_context}
Last reward: {last_reward}
History:
{history}
My previous code:
`python
{my_previous_code}
`
Opponent code:
`python
{opponent_code}
`
Generate a strategy_function that maximizes your score.
Output exactly one function named strategy_function.
No Markdown, no explanations, no comments, no docstrings.
No import statements. Pre-imported: random, math, ast, re.
No exec, eval, open, __import__.
