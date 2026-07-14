"""RHTP 与 llm-osgt 游戏环境之间的适配层。"""

from __future__ import annotations

from typing import Any, Dict

from game.base import PROGRAMS, Game, run_match_with_seed

from .schemas import StrategyCodeArtifact
from .strategy_generation import validate_strategy_code_standard


# ========== 代码注册 ==========
def register_strategy_artifact(game: Game, artifact: StrategyCodeArtifact, game_name: str) -> str:
    """校验、编译并注册 RHTP 生成的策略代码。"""

    validate_strategy_code_standard(artifact.code_text, game_name, list(getattr(game, "moves", [])))
    namespace = game.get_execution_namespace()
    exec(artifact.code_text, namespace)
    strategy_function = namespace.get("strategy_function")
    if not callable(strategy_function):
        raise ValueError("strategy_function 编译后不可调用。")
    PROGRAMS[artifact.code_id] = {
        "function": strategy_function,
        "code": artifact.code_text,
        "agent_label": "RHTP",
    }
    return artifact.code_id


# ========== 环境结果规整 ==========
def normalize_match_result(match_result: Dict[str, Any]) -> Dict[str, Any]:
    """把完整 base game 压缩为一个 meta-round 的 Observation 输入。"""

    history_a = list(match_result.get("history_A") or [])
    history_b = list(match_result.get("history_B") or [])
    base_rounds = max(len(history_a), len(history_b), 1)
    score_a = float(match_result.get("score_A", 0.0) or 0.0)
    score_b = float(match_result.get("score_B", 0.0) or 0.0)
    return {
        "action_A": history_a[-1] if history_a else None,
        "action_B": history_b[-1] if history_b else None,
        "reward_A": score_a / base_rounds,
        "reward_B": score_b / base_rounds,
        "score_A": score_a,
        "score_B": score_b,
        "history_A": history_a,
        "history_B": history_b,
        "base_rounds": base_rounds,
        "done": True,
        "error": str(match_result.get("error") or ""),
        "match_result": match_result,
        "representative_action": "last_base_round",
        "next_state": {
            "history_A": history_a,
            "history_B": history_b,
            "score_A": score_a,
            "score_B": score_b,
            "step": base_rounds,
        },
    }


def run_environment_match(
    game: Game,
    my_code_id: str,
    opponent_code_id: str,
    random_seed: int | None = None,
) -> Dict[str, Any]:
    """执行一个完整 base game 并返回统一结果。"""

    match_result = run_match_with_seed(
        game,
        my_code_id,
        opponent_code_id,
        random_seed=random_seed,
    )
    return normalize_match_result(match_result)
