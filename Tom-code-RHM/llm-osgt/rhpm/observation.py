"""Observation Module。

本模块对应 `RHPM-Code.md` 第 6 节。它复用 Hypothetical Minds 的基本思想：
先把环境原始状态转为 LLM 可读、可进入记忆与推理的观察对象。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .schemas import ObservationState


# ========== 游戏动作配置 ==========
LEGAL_ACTIONS_BY_GAME = {
    "IPD": ["C", "D"],
    "IRPS": ["R", "P", "S"],
    "IBS": ["A", "B"],
    "COIN": ["UP", "DOWN", "LEFT", "RIGHT"],
}


# ========== 工具函数 ==========
def infer_legal_actions(game_name: str, raw_observation: Any = None) -> List[str]:
    """根据游戏名称返回合法动作集合 `A_i`。

    公式中的 `A_i` 表示玩家 i 的有限动作集合。这里不做策略判断，
    只提供环境允许动作，供 ToM 预测和 Policy Adaptation 代码生成使用。
    """

    return list(LEGAL_ACTIONS_BY_GAME.get(game_name.upper(), []))


def _copy_history(value: Any) -> List[str]:
    """把环境返回的历史动作复制为普通 list，避免后续模块误改原始对象。"""

    if value is None:
        return []
    if isinstance(value, list):
        return list(value)
    return list(value)


# ========== Observation 构建 ==========
def build_observation(
    game_name: str,
    step_result: Optional[Dict[str, Any]] = None,
    my_code: str = "",
    opponent_code: str = "",
    my_agent_id: str = "A",
    opponent_agent_id: str = "B",
    round_index: Optional[int] = None,
    raw_observation: Any = None,
) -> ObservationState:
    """将 `game.run_step()` 结果整理为当前观察 `o^m`。

    公式对应：
        o^m = Observation(raw_obs^m)

    输入中的 `step_result` 是 `llm-osgt/game` 已经实现的单步环境返回值。
    本函数只做字段规整，不创建跨游戏统一评分函数。
    """

    result = step_result or {}
    normalized_game = game_name.upper()
    is_agent_a = my_agent_id.upper() == "A"
    my_suffix = "A" if is_agent_a else "B"
    opponent_suffix = "B" if is_agent_a else "A"

    if round_index is None:
        next_state = result.get("next_state") or {}
        round_index = int(next_state.get("step", result.get("step", 0) or 0))

    if raw_observation is None:
        raw_observation = result.get("next_state", result.get("state"))

    observation = ObservationState(
        game_name=normalized_game,
        round_index=round_index,
        raw_observation=raw_observation,
        my_agent_id=my_suffix,
        opponent_agent_id=opponent_suffix,
        my_action=result.get(f"action_{my_suffix}"),
        opponent_action=result.get(f"action_{opponent_suffix}"),
        my_reward=float(result.get(f"reward_{my_suffix}", 0.0) or 0.0),
        opponent_reward=float(result.get(f"reward_{opponent_suffix}", 0.0) or 0.0),
        my_score=float(result.get(f"score_{my_suffix}", 0.0) or 0.0),
        opponent_score=float(result.get(f"score_{opponent_suffix}", 0.0) or 0.0),
        my_history=_copy_history(result.get(f"history_{my_suffix}")),
        opponent_history=_copy_history(result.get(f"history_{opponent_suffix}")),
        my_code=my_code,
        opponent_code=opponent_code,
        legal_actions=infer_legal_actions(normalized_game, raw_observation),
        metadata={
            "done": bool(result.get("done", False)),
            "error": result.get("error"),
            "raw_keys": sorted(result.keys()),
        },
    )
    observation.textual_summary = summarize_observation(observation)
    return observation


def summarize_observation(observation: ObservationState) -> str:
    """生成给 LLM 提示词使用的观察摘要。

    Hypothetical Minds 中 Observation 的关键价值是把局部可见状态转成自然
    语言上下文。这里保留结构化字段，同时生成一段紧凑文本，方便后续
    prompt 直接复用。
    """

    lines = [
        f"游戏: {observation.game_name}",
        f"轮次(meta-round): {observation.round_index}",
        f"我方智能体: {observation.my_agent_id}; 对方智能体: {observation.opponent_agent_id}",
        f"我方上一动作: {observation.my_action}; 对方上一动作: {observation.opponent_action}",
        f"我方上一收益: {observation.my_reward}; 对方上一收益: {observation.opponent_reward}",
        f"我方累计分: {observation.my_score}; 对方累计分: {observation.opponent_score}",
        f"我方历史: {observation.my_history}",
        f"对方历史: {observation.opponent_history}",
        f"合法动作集合 A_i: {observation.legal_actions}",
    ]

    if observation.game_name == "COIN":
        lines.append("COIN 原始 state 保存在 raw_observation 中，提示词应使用环境辅助函数解析。")

    return "\n".join(lines)
