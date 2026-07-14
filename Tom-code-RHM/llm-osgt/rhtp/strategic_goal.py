"""RHTP Strategic Goal Z 生成模块。"""

from __future__ import annotations

from typing import Any, Optional

from .memory import summarize_memory
from .schemas import Hypothesis, MemoryState, ObservationState, StrategicGoal
from .structured_io import parse_mapping


# ========== 确定性后备目标 ==========
def _fallback_goal(
    observation: ObservationState,
    hypothesis: Optional[Hypothesis],
) -> StrategicGoal:
    hypothesis_text = hypothesis.text if hypothesis else "尚无可靠对手假设"
    predicted_behavior = str(
        observation.metadata.get("predicted_opponent_behavior")
        or hypothesis_text
    )
    source_id = hypothesis.hypothesis_id if hypothesis else "none"
    return StrategicGoal(
        goal_id=f"goal_{observation.round_index}",
        source_hypothesis_id=source_id,
        goal_text="在当前对手模型下提高长期收益，同时限制被利用风险。",
        expected_opponent_behavior=predicted_behavior,
        desired_policy_shift="使用历史条件分支响应可观测的对手行为。",
        risk_note="低置信度假设可能导致过早针对单一模式。",
        evidence=hypothesis.behavioral_evidence if hypothesis else observation.textual_summary,
        metadata={"generator": "deterministic_fallback"},
    )


# ========== Goal Z 生成 ==========
def generate_strategic_goal(
    observation: ObservationState,
    memory: MemoryState,
    selected_hypothesis: Optional[Hypothesis],
    llm_client: Optional[Any] = None,
    mock_llm: bool = False,
) -> StrategicGoal:
    """将采信假设转成显式策略目标 ``Z^m``。

    LLM 只生成语义目标，不修改 hypothesis value，也不计算 payoff/regret。
    """

    joint_payload = observation.metadata.get("tom_goal_payload")
    if isinstance(joint_payload, dict) and joint_payload:
        fallback = _fallback_goal(observation, selected_hypothesis)
        return StrategicGoal(
            goal_id=f"goal_{observation.round_index}",
            source_hypothesis_id=fallback.source_hypothesis_id,
            goal_text=str(joint_payload.get("goal_text") or fallback.goal_text),
            expected_opponent_behavior=str(
                joint_payload.get("expected_opponent_behavior")
                or fallback.expected_opponent_behavior
            ),
            desired_policy_shift=str(
                joint_payload.get("desired_policy_shift")
                or fallback.desired_policy_shift
            ),
            risk_note=str(joint_payload.get("risk_note") or fallback.risk_note),
            evidence=str(joint_payload.get("evidence") or fallback.evidence),
            metadata={"generator": "tom_prediction_goal_joint"},
        )

    if mock_llm or llm_client is None:
        return _fallback_goal(observation, selected_hypothesis)

    prompt = f"""You are the Strategic Goal module in RHTP.
Convert the selected opponent hypothesis into one high-level strategic goal.
Do not write code and do not calculate payoff, regret, or hypothesis values.

Game: {observation.game_name}
Legal actions: {observation.legal_actions}
Observation: {observation.textual_summary}
Memory: {summarize_memory(memory)}
Selected hypothesis: {selected_hypothesis}
RHM prediction selection record: {observation.metadata.get("tom_prediction_selection", {})}

Output valid JSON only with keys: goal_text, expected_opponent_behavior,
desired_policy_shift, risk_note, evidence.
"""
    try:
        data = parse_mapping(llm_client.chat(prompt, temperature=0.3, max_tokens=900))
        fallback = _fallback_goal(observation, selected_hypothesis)
        return StrategicGoal(
            goal_id=f"goal_{observation.round_index}",
            source_hypothesis_id=fallback.source_hypothesis_id,
            goal_text=str(data.get("goal_text") or fallback.goal_text),
            expected_opponent_behavior=str(data.get("expected_opponent_behavior") or fallback.expected_opponent_behavior),
            desired_policy_shift=str(data.get("desired_policy_shift") or fallback.desired_policy_shift),
            risk_note=str(data.get("risk_note") or fallback.risk_note),
            evidence=str(data.get("evidence") or fallback.evidence),
            metadata={"generator": "llm"},
        )
    except Exception as exc:
        goal = _fallback_goal(observation, selected_hypothesis)
        goal.metadata["fallback_reason"] = str(exc)
        return goal
