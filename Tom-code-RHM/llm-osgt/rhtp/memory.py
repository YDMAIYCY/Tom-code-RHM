"""RHTP Memory 模块。

该实现沿用 Hypothetical-Minds 的有限历史上下文设计，并按 ``RHTP.md``
把目标、反思、候选策略池、选择记录、最终代码与失败记录分区保存，
便于消融和错误归因。
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Iterable, List, Optional

from .schemas import (
    Hypothesis,
    HypothesisPool,
    MemoryState,
    ObservationState,
    ReflectionState,
    StrategyCandidate,
    StrategicGoal,
    StrategyCodeArtifact,
    StrategySelectionRecord,
)


# ========== Memory 初始化 ==========
def create_memory(max_rounds: int = 10) -> MemoryState:
    """创建空记忆 ``M^0``。"""

    return MemoryState(max_rounds=max_rounds)


# ========== 内部工具 ==========
def _trim(items: List[Any], max_rounds: int) -> None:
    """保留最近窗口；非正窗口表示不截断。"""

    if max_rounds > 0 and len(items) > max_rounds:
        del items[:-max_rounds]


def _short_text(text: str, max_chars: int = 1200) -> str:
    """压缩长代码或长文本，控制下一轮提示词长度。"""

    return text if len(text) <= max_chars else text[:max_chars] + "\n...<truncated>"


def _trim_all(memory: MemoryState) -> None:
    partitions: Iterable[List[Any]] = (
        memory.observations,
        memory.action_history,
        memory.reward_history,
        memory.hypothesis_history,
        memory.selected_goal_history,
        memory.reflection_history,
        memory.strategy_pool_history,
        memory.strategy_selection_history,
        memory.code_history,
        memory.failure_history,
    )
    for partition in partitions:
        _trim(partition, memory.max_rounds)


# ========== Memory 更新 ==========
def update_memory(
    memory: MemoryState,
    observation: ObservationState,
    hypothesis_pool: Optional[HypothesisPool] = None,
    selected_hypothesis: Optional[Hypothesis] = None,
    strategic_goal: Optional[StrategicGoal] = None,
    reflection: Optional[ReflectionState] = None,
    strategy_candidates: Optional[List[StrategyCandidate]] = None,
    strategy_selection: Optional[StrategySelectionRecord] = None,
    generated_code: Optional[StrategyCodeArtifact] = None,
) -> MemoryState:
    """执行 ``M^m = UpdateMemory(M^{m-1}, O^m, artifacts^m)``。

    此函数只负责记录、摘要和窗口截断；它不重新计算假设 value、regret
    或 strategy selection 分数，确保各模块的责任边界清晰。
    """

    round_index = observation.round_index
    memory.observations.append(observation)
    memory.action_history.append({
        "round_index": round_index,
        "my_action": observation.my_action,
        "opponent_action": observation.opponent_action,
        "my_history": list(observation.my_history),
        "opponent_history": list(observation.opponent_history),
    })
    memory.reward_history.append({
        "round_index": round_index,
        "my_reward": observation.my_reward,
        "opponent_reward": observation.opponent_reward,
        "my_score": observation.my_score,
        "opponent_score": observation.opponent_score,
    })

    if hypothesis_pool is not None:
        memory.hypothesis_history.append({
            "round_index": round_index,
            "selected_hypothesis_id": selected_hypothesis.hypothesis_id if selected_hypothesis else None,
            "hypotheses": [asdict(item) for item in hypothesis_pool.hypotheses],
        })
    if strategic_goal is not None:
        memory.selected_goal_history.append(asdict(strategic_goal))
    if reflection is not None:
        memory.reflection_history.append(asdict(reflection))
    if strategy_candidates is not None:
        memory.strategy_pool_history.append({
            "round_index": round_index,
            "capacity": 6,
            "candidates": [
                {
                    **asdict(item),
                    "code_text": _short_text(item.code_text, 500),
                }
                for item in strategy_candidates
            ],
        })
    if strategy_selection is not None:
        memory.strategy_selection_history.append(asdict(strategy_selection))
    if generated_code is not None:
        code_record = asdict(generated_code)
        code_record["code_text"] = _short_text(generated_code.code_text)
        code_record["observed_reward"] = observation.my_reward
        memory.code_history.append(code_record)

        # RHTP 的代码记忆不仅用于审计，也作为验证失败时的策略保留机制。
        # 只让可执行代码参与比较，防止一次 API/格式失败抹掉已经验证过的策略。
        if generated_code.validation_status in {"valid", "valid_fallback"}:
            best_reward = float(memory.metadata.get("best_code_reward", float("-inf")))
            if observation.my_reward > best_reward:
                memory.metadata.update({
                    "best_code_id": generated_code.code_id,
                    "best_code_text": generated_code.code_text,
                    "best_code_reward": observation.my_reward,
                    "best_code_round": round_index,
                })

    if observation.execution_error:
        memory.failure_history.append({
            "round_index": round_index,
            "stage": "environment",
            "error": observation.execution_error,
        })
    if generated_code and generated_code.validation_errors:
        memory.failure_history.append({
            "round_index": round_index,
            "stage": "strategy_code_validation",
            "error": "; ".join(generated_code.validation_errors),
        })

    _trim_all(memory)
    return memory


# ========== Prompt 摘要 ==========
def summarize_memory(memory: MemoryState) -> str:
    """生成供 TOM、Reflexion、策略生成与策略选择共享的紧凑摘要。"""

    sections = [
        f"最近动作: {memory.action_history[-5:]}",
        f"最近收益: {memory.reward_history[-5:]}",
        f"最近假设: {memory.hypothesis_history[-3:]}",
        f"最近目标: {memory.selected_goal_history[-3:]}",
        f"最近反思: {memory.reflection_history[-3:]}",
        f"最近候选策略池: {memory.strategy_pool_history[-2:]}",
        f"最近策略选择: {memory.strategy_selection_history[-3:]}",
        f"最近代码结果: {memory.code_history[-3:]}",
        "历史最佳代码: " + str({
            "code_id": memory.metadata.get("best_code_id"),
            "reward": memory.metadata.get("best_code_reward"),
            "round_index": memory.metadata.get("best_code_round"),
            "code_excerpt": _short_text(str(memory.metadata.get("best_code_text", "")), 1800),
        }),
        f"最近失败: {memory.failure_history[-3:]}",
    ]
    return _short_text("\n".join(sections), max_chars=6000)
