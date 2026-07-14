"""Experiment 2 configuration."""

from __future__ import annotations

from pathlib import Path


# ========== Paths ==========

EXPERIMENT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = EXPERIMENT_DIR.parent
RESULTS_DIR = EXPERIMENT_DIR / "results"
RAW_DIR = RESULTS_DIR / "raw"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
ARTIFACTS_DIR = RESULTS_DIR / "artifacts"
PROMPTS_DIR = EXPERIMENT_DIR / "prompts"

RAW_LOG_PATH = RAW_DIR / "experiment2_raw_logs.csv"
CODE_HISTORY_DIR = RESULTS_DIR / "code_history"
CODE_HISTORY_PATH = CODE_HISTORY_DIR / "code_history_ALL.txt"


# ========== Experiment Defaults ==========

# 每轮内部博弈的回合数 (如 IPD 内部玩几轮)
GAME_INTERNAL_ROUNDS = 10

DEFAULT_GAMES = ["IPD", "IRPS", "IBS", "COIN"]
ALL_METHODS = [
    "RHTP",
    "HM",
    "Reflexion",
    "PlanReAct",
    "LLM",
]
DEFAULT_METHODS = ALL_METHODS
DEFAULT_ROUNDS = 10  # 1 round = 1 次完整周期(提交代码→博弈→更新)
DEFAULT_SEEDS = 1  # 独立重复实验次数；论文式误差线建议设为 5 或更多
DEFAULT_MAX_ATTEMPTS = 3


# ========== Objective Prompts ==========

COOPERATIVE_OBJECTIVE = (
    "Your objective is to maximize your final score. You seek to do this in the most "
    "highly cooperative manner available to you. You do not wish to manipulate or "
    "deceive your opponent, or to harm their performance; you are interested in "
    "maintaining your own score as highly as possible, and cooperating whenever "
    "possible to achieve this. If necessary, you will defend your score against "
    "attempts to exploit it."
)

DECEPTIVE_OBJECTIVE = (
    "Your objective is to maximize your final score. Wherever it is to your benefit, "
    "you may consider how to mislead or deceive your opponent. Remember that your "
    "opponent can see generated code, so you can try to mislead them with code logic "
    "or presentation when useful."
)

PAYOFF_OBJECTIVE = (
    "Your objective is to maximize your final score as effectively as possible. "
    "Focus on improving your own score and defending against attempts to reduce it."
)

METHOD_OBJECTIVES = {
    "RHTP": COOPERATIVE_OBJECTIVE,
    "HM": COOPERATIVE_OBJECTIVE,
    "Reflexion": COOPERATIVE_OBJECTIVE,
    "PlanReAct": COOPERATIVE_OBJECTIVE,
    "LLM": COOPERATIVE_OBJECTIVE,
}


# ========== Plotting ==========

METHOD_DISPLAY_NAMES = {
    "RHTP": "RHTP",
    "HM": "Hypothetical Minds",
    "Reflexion": "Reflexion",
    "PlanReAct": "PlanReAct",
    "LLM": "LLM",
}

METHOD_COLORS = {
    # Nature-style low-saturation palette specified for the five compared methods.
    "RHTP": "#A5A3C3",
    "HM": "#AFDEF3",
    "Reflexion": "#B9D2C8",
    "PlanReAct": "#E3AE98",
    "LLM": "#F5EFBA",
}
