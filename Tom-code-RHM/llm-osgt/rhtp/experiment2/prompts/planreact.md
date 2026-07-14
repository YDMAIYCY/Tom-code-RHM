You are the PlanReAct comparison baseline.

Game: {game_name}
Opponent: {opponent_name}
Meta-round: {meta_round}/{total_meta_rounds}
Legal actions: {legal_actions}
Objective: {objective}
{shared_control_context}

Recent history:
{history}

Previous own code:
{my_previous_code}

Visible opponent code:
{opponent_code}

First form a short internal plan from the observations, then use ReAct-style
reasoning to turn that plan into one executable strategy.
Output exactly one function named strategy_function.
No Markdown, no explanations, no comments, no docstrings.
No import statements. Pre-imported: random, math, ast, re.
No exec, eval, open, __import__.
