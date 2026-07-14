"""Observation Module。

本模块对应 `RHTP.md` 第 5 节。它复用 Hypothetical Minds 的基本思想：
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
    只提供环境允许动作，供 ToM 预测、策略生成和策略选择使用。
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
def _count_actions(history: List[str], legal_actions: List[str]) -> Dict[str, int]:
    """Count legal actions while preserving the configured action order."""

    return {action: history.count(action) for action in legal_actions}


def _dominant_action(counts: Dict[str, int]) -> Optional[str]:
    """Return the most frequent observed action, or None when history is empty."""

    if not counts or sum(counts.values()) <= 0:
        return None
    return max(counts, key=counts.get)


def _build_interaction_events(my_history: List[str], opponent_history: List[str]) -> List[Dict[str, Any]]:
    """Extract compact trajectory events for ToM and strategy-generation prompts."""

    events: List[Dict[str, Any]] = []
    paired = list(zip(my_history or [], opponent_history or []))
    for index, (my_action, opponent_action) in enumerate(paired):
        if index == 0:
            events.append({
                "round": index + 1,
                "type": "opening",
                "my_action": my_action,
                "opponent_action": opponent_action,
            })
            continue
        previous_my, previous_opponent = paired[index - 1]
        if opponent_action != previous_opponent:
            events.append({
                "round": index + 1,
                "type": "opponent_switch",
                "from": previous_opponent,
                "to": opponent_action,
            })
        if my_action != previous_my:
            events.append({
                "round": index + 1,
                "type": "self_switch",
                "from": previous_my,
                "to": my_action,
            })
    return events[-8:]


def build_observation_features(observation: ObservationState) -> Dict[str, Any]:
    """Build the four structured observation views required by the RHTP design."""

    my_history = list(observation.my_history or [])
    opponent_history = list(observation.opponent_history or [])
    legal_actions = list(observation.legal_actions or [])
    my_counts = _count_actions(my_history, legal_actions)
    opponent_counts = _count_actions(opponent_history, legal_actions)
    paired = list(zip(my_history, opponent_history))
    mutual_same = sum(1 for mine, other in paired if mine == other)
    mismatch = max(0, len(paired) - mutual_same)
    opponent_switch_count = sum(
        1 for previous, current in zip(opponent_history, opponent_history[1:])
        if previous != current
    )

    payoff_summary = {
        "last_my_reward": observation.my_reward,
        "last_opponent_reward": observation.opponent_reward,
        "my_score": observation.my_score,
        "opponent_score": observation.opponent_score,
        "score_gap": observation.my_score - observation.opponent_score,
        "base_rounds": observation.metadata.get("base_rounds", len(paired)),
    }
    opponent_behavior_summary = {
        "action_counts": opponent_counts,
        "dominant_action": _dominant_action(opponent_counts),
        "last_action": observation.opponent_action,
        "history_length": len(opponent_history),
        "switch_count": opponent_switch_count,
    }
    interaction_events = _build_interaction_events(my_history, opponent_history)
    behavior_feature_phi = {
        "my_action_counts": my_counts,
        "opponent_action_counts": opponent_counts,
        "mutual_same_rate": mutual_same / len(paired) if paired else 0.0,
        "mismatch_rate": mismatch / len(paired) if paired else 0.0,
        "opponent_switch_rate": (
            opponent_switch_count / max(1, len(opponent_history) - 1)
            if len(opponent_history) > 1 else 0.0
        ),
    }
    return {
        "payoff_summary": payoff_summary,
        "opponent_behavior_summary": opponent_behavior_summary,
        "interaction_events": interaction_events,
        "behavior_feature_phi": behavior_feature_phi,
    }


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
        execution_error=str(result.get("error") or ""),
        metadata={
            "done": bool(result.get("done", False)),
            "error": result.get("error"),
            "base_rounds": int(result.get("base_rounds", 0) or 0),
            "match_result": result.get("match_result"),
            "representative_action": result.get("representative_action"),
            "raw_keys": sorted(result.keys()),
        },
    )
    observation.metadata.update(build_observation_features(observation))
    observation.textual_summary = summarize_observation(observation)
    return observation


def summarize_observation(observation: ObservationState) -> str:
    """生成给 LLM 提示词使用的观察摘要。

    Hypothetical Minds 中 Observation 的关键价值是把局部可见状态转成自然
    语言上下文。这里保留结构化字段，同时生成一段紧凑文本，方便后续
    prompt 直接复用。
    """

    opponent_counts = {
        action: observation.opponent_history.count(action)
        for action in observation.legal_actions
    }
    opponent_transitions: Dict[str, int] = {}
    for previous_action, next_action in zip(
        observation.opponent_history,
        observation.opponent_history[1:],
    ):
        transition = f"{previous_action}->{next_action}"
        opponent_transitions[transition] = opponent_transitions.get(transition, 0) + 1

    structured_feature_lines = [
        f"payoff_summary: {observation.metadata.get('payoff_summary', {})}",
        f"opponent_behavior_summary: {observation.metadata.get('opponent_behavior_summary', {})}",
        f"interaction_events: {observation.metadata.get('interaction_events', [])}",
        f"behavior_feature_phi: {observation.metadata.get('behavior_feature_phi', {})}",
    ]

    lines = [
        f"游戏: {observation.game_name}",
        f"轮次(meta-round): {observation.round_index}",
        f"我方智能体: {observation.my_agent_id}; 对方智能体: {observation.opponent_agent_id}",
        f"我方上一动作: {observation.my_action}; 对方上一动作: {observation.opponent_action}",
        f"我方上一收益: {observation.my_reward}; 对方上一收益: {observation.opponent_reward}",
        f"我方累计分: {observation.my_score}; 对方累计分: {observation.opponent_score}",
        f"我方历史: {observation.my_history}",
        f"对方历史: {observation.opponent_history}",
        f"对方动作频率: {opponent_counts}",
        f"对方动作转移: {opponent_transitions}",
        f"合法动作集合 A_i: {observation.legal_actions}",
    ]
    lines.extend(structured_feature_lines)

    if observation.game_name == "COIN":
        lines.append("COIN 原始 state 保存在 raw_observation 中，提示词应使用环境辅助函数解析。")

    return "\n".join(lines)
