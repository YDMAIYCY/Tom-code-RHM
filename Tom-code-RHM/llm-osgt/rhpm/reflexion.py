"""Reflexion Module。

本模块对应 `RHPM-Code.md` 第 9 节，并严格使用 RHM 的 regret calculation。
它只负责根据上一轮动作生成回顾性反思信号 `s_m`。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from .schemas import Hypothesis, MemoryState, ObservationState, ReflectionState


# ========== 阶段博弈收益表 ==========
# 这些收益表与 llm-osgt/game 中 IPD、IRPS、IBS 环境保持一致。
PAYOFFS_BY_GAME: Dict[str, Dict[Tuple[str, str], Tuple[float, float]]] = {
    "IPD": {
        ("C", "C"): (3, 3),
        ("C", "D"): (0, 5),
        ("D", "C"): (5, 0),
        ("D", "D"): (1, 1),
    },
    "IRPS": {
        ("R", "R"): (0, 0),
        ("R", "P"): (-1, 1),
        ("R", "S"): (1, -1),
        ("P", "R"): (1, -1),
        ("P", "P"): (0, 0),
        ("P", "S"): (-1, 1),
        ("S", "R"): (-1, 1),
        ("S", "P"): (1, -1),
        ("S", "S"): (0, 0),
    },
    "IBS": {
        ("A", "A"): (10, 7),
        ("A", "B"): (0, 0),
        ("B", "A"): (0, 0),
        ("B", "B"): (7, 10),
    },
}


# ========== regret 计算 ==========
def get_payoff(
    game_name: str,
    my_action: str,
    opponent_action: str,
    player_index: int = 0,
) -> float:
    """返回阶段博弈收益 `u_i(a_i, a_-i)`。"""

    payoff_table = PAYOFFS_BY_GAME.get(game_name.upper(), {})
    payoff_pair = payoff_table.get((my_action, opponent_action), (0.0, 0.0))
    return float(payoff_pair[player_index])


def compute_best_response(
    game_name: str,
    opponent_action: str,
    legal_actions: Optional[List[str]] = None,
) -> Tuple[Optional[str], float]:
    """固定对方动作时，寻找我方事后最优动作 `a_i*`。

    公式对应：
        a_i* = argmax_{a_i in A_i} u_i(a_i, a_-i)
    """

    actions = legal_actions or []
    if not actions:
        return None, 0.0

    best_action = None
    best_payoff = float("-inf")
    for action in actions:
        payoff = get_payoff(game_name, action, opponent_action, player_index=0)
        if payoff > best_payoff:
            best_action = action
            best_payoff = payoff
    return best_action, best_payoff


def compute_regret(
    game_name: str,
    my_action: str,
    opponent_action: str,
    legal_actions: Optional[List[str]] = None,
) -> Tuple[float, Optional[str], float, float]:
    """计算 RHM Reflexion 使用的 regret。

    公式对应：
        Regret_i(a_i, a_-i)
        = u_i(a_i*, a_-i) - u_i(a_i, a_-i)

    对 COIN 这类状态依赖环境，单步 payoff 不是固定矩阵；当前阶段先返回
    0 regret，并在反思文本中说明后续需接入环境状态估值器。
    """

    if game_name.upper() == "COIN":
        return 0.0, my_action, 0.0, 0.0

    best_action, best_payoff = compute_best_response(game_name, opponent_action, legal_actions)
    actual_payoff = get_payoff(game_name, my_action, opponent_action, player_index=0)
    return max(0.0, best_payoff - actual_payoff), best_action, actual_payoff, best_payoff


# ========== Reflection 构建 ==========
def build_reflection(
    observation: ObservationState,
    memory: Optional[MemoryState] = None,
    best_hypothesis: Optional[Hypothesis] = None,
    previous_code_id: Optional[str] = None,
) -> ReflectionState:
    """根据当前观察构建反思信号 `s_m`。

    输入对应：
        (M^m, h_*^m, c_i^{m-1}, a_i^{m-1}, a_-i^{m-1}, r_i^{m-1})

    输出对应：
        s_m = Reflexion(Regret_i^m, M^m, h_*^m, c_i^{m-1})
    """

    if observation.my_action is None or observation.opponent_action is None:
        return ReflectionState(
            round_index=observation.round_index,
            adaptation_note="本轮尚无完整动作结果，暂不计算 regret。",
        )

    regret, best_action, actual_payoff, best_payoff = compute_regret(
        observation.game_name,
        observation.my_action,
        observation.opponent_action,
        observation.legal_actions,
    )

    prediction_diagnosis = "当前没有可用 ToM 最可靠假设。"
    if best_hypothesis is not None:
        prediction_diagnosis = (
            f"当前最可靠假设 {best_hypothesis.hypothesis_id}: "
            f"{best_hypothesis.text}; value={best_hypothesis.value:.3f}。"
        )

    if observation.game_name == "COIN":
        decision_diagnosis = "COIN 是状态依赖环境，当前阶段未用固定矩阵计算 regret。"
    elif regret <= 0:
        decision_diagnosis = "上一轮动作在观察到的对手动作下达到事后最优或无明显损失。"
    else:
        decision_diagnosis = (
            f"上一轮动作 {observation.my_action} 相比事后最优动作 {best_action} "
            f"损失 {regret:.3f}。"
        )

    return ReflectionState(
        round_index=observation.round_index,
        regret_value=regret,
        best_response_action=best_action,
        actual_action=observation.my_action,
        opponent_action=observation.opponent_action,
        payoff_actual=actual_payoff,
        payoff_best_response=best_payoff,
        decision_diagnosis=decision_diagnosis,
        prediction_diagnosis=prediction_diagnosis,
        code_diagnosis=f"上一轮策略代码: {previous_code_id or 'unknown'}。",
        adaptation_note=(
            "Policy Adaptation 应优先保留 regret 低且收益稳定的代码；"
            "若 regret 上升或收益下降，则比较代码池候选代码或生成新代码。"
        ),
        metadata={"memory_rounds": len(memory.observations) if memory else 0},
    )


def build_computed_regret_record(reflection: ReflectionState) -> Dict[str, object]:
    """整理可传给 LLM 的 regret 已计算记录。

    与 RHM/Hypothetical-Minds 的计算边界对齐：
        - 程序根据环境收益表或环境结果计算 regret；
        - LLM 不重新计算 best response、payoff 或 regret；
        - LLM 只解释这些数值对策略更新意味着什么。
    """

    return {
        "round_index": reflection.round_index,
        "actual_action": reflection.actual_action,
        "opponent_action": reflection.opponent_action,
        "computed_best_response_action": reflection.best_response_action,
        "computed_payoff_actual": reflection.payoff_actual,
        "computed_payoff_best_response": reflection.payoff_best_response,
        "computed_regret_value": reflection.regret_value,
        "meaning": (
            "Regret is computed by code as the payoff gap between the best response "
            "to the observed opponent action and the action actually taken. A larger "
            "computed_regret_value means the previous strategy code lost more value "
            "relative to the hindsight best response."
        ),
    }
