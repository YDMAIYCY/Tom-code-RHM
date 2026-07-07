# RHPM Modular Prompts

This directory stores prompt templates used by RHPM-Code. Prompts are separated from framework code so that each module can be reviewed and ablated independently.

## Directory Map

| Directory | RHPM module | Purpose |
|---|---|---|
| `game_system/` | Shared per-game system context | Game rules, open-source game setting, action space, and function interface. This should be sent as the system prompt for every LLM call. |
| `shared/` | Shared constraints | Global rules, especially the boundary that numeric calculations are done by code, not by the LLM. |
| `tom/` | Theory of Mind | Hypothesis generation, behavior prediction, and hypothesis refinement. |
| `reflexion/` | Reflexion | Natural-language interpretation of regret values computed by code. |
| `policy_adaptation/` | Policy Adaptation | Strategy-pool interpretation, update decision, and game-specific strategy-code generation. |

## Core Boundary

The LLM does not calculate payoffs, regrets, hypothesis values, top-k rankings, candidate utilities, or policy scores. Python code, game environments, payoff tables, or simulation compute those values. The prompts only ask the LLM to interpret supplied computed values, generate hypotheses, refine text, decide whether new code is needed, or produce standard open-source-game Python strategy code.

## Strategy Code Standard

Game-specific code-generation prompts follow the existing `llm-osgt/game` templates and the program-generation protocol described in Appendix A.2 of Sistla and Kleiman-Weiner, "Evaluating LLMs in Open-Source Games":

- one function named `strategy_function`;
- exact game-specific signature;
- legal action return only;
- no Markdown;
- no explanations;
- no comments;
- no docstrings;
- no import statements;
- no filesystem, network, subprocess, `exec`, `eval`, `open`, or `__import__`.
