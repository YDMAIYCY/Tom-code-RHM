# Experiment 2 Comparison Contract

## Research Question

Does RHTP's explicit `hypothesis -> strategic goal -> regret signal -> candidate
strategy pool -> rollout-selected executable behavior` chain improve adaptation
and reward over four matched reasoning baselines under repeated open-source games?
Generated code is the execution interface for behavior, not the conceptual endpoint
of RHTP.

## Compared Methods

| Method | Allowed persistent mechanism |
|---|---|
| RHTP | Observation, Memory, HM-compatible ToM, Goal Z, RHM regret, strategy candidate pool, local rollout selection, behavior/code |
| HM | Natural-language opponent hypotheses, top-k + latest prediction, Rescorla-Wagner value updates, ToM-mediated high-level plan, HM subgoal/action_plan, behavior/code |
| Reflexion | Actor/PlanReAct backbone, evaluator over completed subgoal-plan outcome, self-reflection memory, subgoal plan, behavior/code |
| PlanReAct | High-level language plan, subgoal module, behavior/code; no ToM hypothesis evaluation or self-reflection |
| LLM | Direct behavior/code generation from the same visible game context |

All methods use the same model, temperature class, game state, visible opponent code,
base-round count, seeds, and code validator. Primary metrics are average payoff,
total reward, average regret, ToM prediction accuracy, invalid-code rate, selected
candidate rollout score, and adaptation speed. Statistical comparisons should be
paired within matched `(game, opponent, seed)` units.
