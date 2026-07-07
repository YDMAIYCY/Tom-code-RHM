"""Memory Module。

本模块对应 `RHPM-Code.md` 第 7 节。它复用 Hypothetical Minds 的记忆思路：
保存过去观察、动作、收益、代码摘要、假设变化和反思结果。
"""

from __future__ import annotations

from typing import Any, List, Optional

from .schemas import (
    HypothesisPool,
    MemoryState,
    ObservationState,
    ReflectionState,
    StrategyCodeCandidate,
)


# ========== Memory 初始化 ==========
def create_memory(max_rounds: int = 10) -> MemoryState:
    """创建空记忆 `M^0`。"""

    return MemoryState(max_rounds=max_rounds)


# ========== 内部工具 ==========
def _trim_to_recent(items: List[Any], max_rounds: int) -> None:
    """只保留最近 `max_rounds` 条记录，避免上下文无限增长。"""

    if max_rounds <= 0:
        return
    del items[:-max_rounds]


def _short_code(code_text: str, max_chars: int = 500) -> str:
    """保存代码摘要，避免 Memory 中反复塞入完整长代码。"""

    if len(code_text) <= max_chars:
        return code_text
    return code_text[:max_chars] + "\n# ... code truncated in memory ..."


# ========== Memory 更新 ==========
def update_memory(
    memory: MemoryState,
    observation: ObservationState,
    reflection: Optional[ReflectionState] = None,
    selected_code: Optional[StrategyCodeCandidate] = None,
    hypothesis_pool: Optional[HypothesisPool] = None,
) -> MemoryState:
    """将当前观察和上一轮结果写入记忆 `M^m`。

    公式对应：
        M^m = UpdateMemory(M^{m-1}, o^m, outcome^{m-1})

    这里的 UpdateMemory 是工程实现里的追加、摘要与截断操作。
    它不引入新优化目标，也不替代 ToM 或 Policy Adaptation 的评估。
    """

    memory.observations.append(observation)
    memory.action_history.append(
        {
            "round_index": observation.round_index,
            "my_action": observation.my_action,
            "opponent_action": observation.opponent_action,
        }
    )
    memory.reward_history.append(
        {
            "round_index": observation.round_index,
            "my_reward": observation.my_reward,
            "opponent_reward": observation.opponent_reward,
            "my_score": observation.my_score,
            "opponent_score": observation.opponent_score,
        }
    )
    memory.code_history.append(
        {
            "round_index": observation.round_index,
            "selected_code_id": selected_code.code_id if selected_code else None,
            "selected_code_summary": selected_code.strategy_summary if selected_code else "",
            "selected_code_text": _short_code(selected_code.code_text) if selected_code else "",
            "my_code_observed": _short_code(observation.my_code),
            "opponent_code_observed": _short_code(observation.opponent_code),
        }
    )

    if hypothesis_pool is not None:
        memory.hypothesis_history.append(
            {
                "round_index": observation.round_index,
                "hypotheses": [
                    {
                        "hypothesis_id": h.hypothesis_id,
                        "text": h.text,
                        "value": h.value,
                        "validated": h.validated,
                        "predicted_action": h.predicted_action,
                    }
                    for h in hypothesis_pool.hypotheses
                ],
            }
        )

    if reflection is not None:
        memory.reflection_history.append(
            {
                "round_index": reflection.round_index,
                "regret_value": reflection.regret_value,
                "best_response_action": reflection.best_response_action,
                "actual_action": reflection.actual_action,
                "opponent_action": reflection.opponent_action,
                "adaptation_note": reflection.adaptation_note,
            }
        )

    _trim_to_recent(memory.observations, memory.max_rounds)
    _trim_to_recent(memory.action_history, memory.max_rounds)
    _trim_to_recent(memory.reward_history, memory.max_rounds)
    _trim_to_recent(memory.code_history, memory.max_rounds)
    _trim_to_recent(memory.hypothesis_history, memory.max_rounds)
    _trim_to_recent(memory.reflection_history, memory.max_rounds)
    return memory


def summarize_memory(memory: MemoryState) -> str:
    """生成给 ToM、Reflexion、Policy Adaptation 使用的记忆摘要。"""

    return "\n".join(
        [
            f"最近动作历史: {memory.action_history}",
            f"最近收益历史: {memory.reward_history}",
            f"最近策略代码摘要: {memory.code_history}",
            f"最近假设变化: {memory.hypothesis_history}",
            f"最近反思记录: {memory.reflection_history}",
        ]
    )
