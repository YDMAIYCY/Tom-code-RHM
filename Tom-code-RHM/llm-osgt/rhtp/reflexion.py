"""Reflexion Module。

本模块对应 `RHTP.md` 第 8 节，并使用程序化 regret calculation。
它只负责根据上一轮动作生成回顾性反思信号 `s_m`。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from .schemas import Hypothesis, MemoryState, ObservationState, ReflectionState


# ========== 阶段博弈收益表 ==========
# IPD 与当前实验环境保持同一 payoff 尺度，避免 prompt、日志和 regret 数值不一致。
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


def compute_average_regret(
    game_name: str,
    my_history: List[str],
    opponent_history: List[str],
    legal_actions: Optional[List[str]] = None,
) -> Tuple[float, Optional[str], float, float]:
    """Compute regret over a full base-game history.

    One meta-round now executes one complete base game. Reflection therefore
    uses a trajectory-aware regret signal. For repeated IPD, naive per-step
    hindsight regret says "defect against every observed C", which is wrong
    against reciprocal strategies such as Tit for Tat because it ignores future
    retaliation. Cooperative reciprocal trajectories are therefore treated as
    zero-regret, while trajectories that trigger retaliation are compared
    against a mutual-cooperation benchmark.
    """

    if game_name.upper() == "COIN":
        last_action = my_history[-1] if my_history else None
        return 0.0, last_action, 0.0, 0.0

    paired_history = list(zip(my_history or [], opponent_history or []))
    if not paired_history:
        return 0.0, None, 0.0, 0.0

    if game_name.upper() == "IPD":
        actual_total = sum(
            get_payoff(game_name, my_action, opponent_action, player_index=0)
            for my_action, opponent_action in paired_history
        )
        actual_average = actual_total / len(paired_history)
        my_defect_rate = sum(1 for action, _ in paired_history if action == "D") / len(paired_history)
        opponent_defect_rate = sum(1 for _, action in paired_history if action == "D") / len(paired_history)

        # Mutual cooperation is the intended long-horizon fixed point under the
        # cooperative objective. Do not turn it into a false "should have
        # defected" reflection signal.
        if my_defect_rate <= 0.1 and opponent_defect_rate <= 0.1:
            return 0.0, "C", actual_average, actual_average

        # If our prior defection is followed by opponent defection, the observed
        # trajectory already contains evidence of retaliation. Benchmark against
        # sustained mutual cooperation rather than one-step exploitation.
        retaliation_events = sum(
            1
            for index in range(1, len(paired_history))
            if paired_history[index - 1][0] == "D" and paired_history[index][1] == "D"
        )
        if retaliation_events:
            cooperative_payoff = get_payoff(game_name, "C", "C", player_index=0)
            regret = max(0.0, cooperative_payoff - actual_average)
            return regret, "C", actual_average, cooperative_payoff

    regret_total = 0.0
    actual_total = 0.0
    best_total = 0.0
    last_best_action: Optional[str] = None

    for my_action, opponent_action in paired_history:
        regret, best_action, actual_payoff, best_payoff = compute_regret(
            game_name,
            my_action,
            opponent_action,
            legal_actions,
        )
        regret_total += regret
        actual_total += actual_payoff
        best_total += best_payoff
        last_best_action = best_action

    count = len(paired_history)
    return (
        regret_total / count,
        last_best_action,
        actual_total / count,
        best_total / count,
    )


# ========== Reflection 构建 ==========
def _build_reflection_summary(memory: Optional[MemoryState]) -> str:
    """从 Memory 中提取最近的反思摘要，供 Reflexion prompt 使用。"""
    if not memory or not memory.reflection_history:
        return "尚无历史反思。"
    recent = memory.reflection_history[-3:] if len(memory.reflection_history) >= 3 else memory.reflection_history
    lines = []
    for ref in recent:
        if isinstance(ref, dict):
            note = ref.get("adaptation_note", ref.get("decision_diagnosis", ""))
        else:
            note = getattr(ref, "adaptation_note", getattr(ref, "decision_diagnosis", ""))
        if note:
            lines.append(f"  - {note}")
    return "\n".join(lines) if lines else "无近期反思信号。"


def _coin_rollout_regret(
    observation: ObservationState,
) -> Optional[Tuple[float, Optional[str], float, float, Dict[str, Any]]]:
    rollout = observation.metadata.get("coin_rollout_regret") if observation.metadata else None
    if not isinstance(rollout, dict):
        return None
    regret = float(rollout.get("regret", 0.0) or 0.0)
    best_action = str(rollout.get("best_candidate") or "coin_rollout_candidate")
    actual_payoff = float(rollout.get("actual_average_reward", observation.my_reward) or 0.0)
    best_payoff = float(rollout.get("best_candidate_average_reward", actual_payoff) or 0.0)
    return regret, best_action, actual_payoff, best_payoff, rollout


def _classify_regret_level(regret: float) -> str:
    """Convert numeric regret into a stable label for logs and prompts."""

    if regret <= 0.05:
        return "none"
    if regret <= 0.5:
        return "low"
    if regret <= 1.5:
        return "medium"
    return "high"


def _diagnose_failure_patterns(
    observation: ObservationState,
    regret: float,
    best_action: Optional[str],
) -> Dict[str, List[str]]:
    """Derive failure-mode tags without asking the LLM to recompute regret."""

    my_history = list(observation.my_history or [])
    opponent_history = list(observation.opponent_history or [])
    failure_modes: List[str] = []
    avoid_patterns: List[str] = []
    encourage_patterns: List[str] = []

    if regret > 0:
        failure_modes.append("hindsight_regret")
        if best_action is not None:
            encourage_patterns.append(f"include_candidates_that_can_choose_{best_action}")

    if observation.game_name == "IPD":
        if opponent_history and opponent_history.count("D") / len(opponent_history) >= 0.6:
            if my_history and my_history.count("C") / len(my_history) >= 0.6:
                failure_modes.append("over_cooperation")
                avoid_patterns.append("unconditional_cooperation_against_frequent_defection")
                encourage_patterns.append("conditional_defense_after_defection_evidence")
        if my_history and my_history.count("D") / len(my_history) >= 0.4:
            if opponent_history and opponent_history.count("D") / len(opponent_history) >= 0.4:
                failure_modes.append("retaliation_cycle")
                avoid_patterns.append("unnecessary_defection_that_triggers_retaliation")
                encourage_patterns.append("repair_path_to_mutual_cooperation")
    elif observation.game_name == "IBS":
        mismatches = sum(1 for mine, other in zip(my_history, opponent_history) if mine != other)
        if mismatches:
            failure_modes.append("coordination_failure")
            avoid_patterns.append("switching_without_coordination_evidence")
            encourage_patterns.append("coordinate_on_observed_convention")
    elif observation.game_name == "IRPS" and regret > 0:
        failure_modes.append("counter_prediction_error")
        avoid_patterns.append("fixed_cycle_when_opponent_pattern_changed")
        encourage_patterns.append("counter_recent_dominant_action")
    elif observation.game_name == "COIN" and regret > 0:
        failure_modes.append("spatial_targeting_loss")
        avoid_patterns.append("moving_away_from_high_value_coin")
        encourage_patterns.append("prefer_rollout_best_spatial_rule")

    if not failure_modes:
        encourage_patterns.append("preserve_low_regret_behavior")

    return {
        "failure_modes": sorted(set(failure_modes)),
        "avoid_patterns": sorted(set(avoid_patterns)),
        "encourage_patterns": sorted(set(encourage_patterns)),
    }


def build_reflection(
    observation: ObservationState,
    memory: Optional[MemoryState] = None,
    best_hypothesis: Optional[Hypothesis] = None,
    previous_code_id: Optional[str] = None,
    llm_client: Optional[Any] = None,
) -> ReflectionState:
    """根据当前观察构建反思信号 `s_m`。

    输入对应：
        (M^m, h_*^m, c_i^{m-1}, a_i^{m-1}, a_-i^{m-1}, r_i^{m-1})

    输出对应：
        s_m = Reflexion(Regret_i^m, M^m, h_*^m, c_i^{m-1})

    LLM 增强（新增）：
        如果有 llm_client，则调用 reflexion/reflection.md 提示词生成
        自然语言反思信号（decision_diagnosis, prediction_diagnosis,
        code_diagnosis, adaptation_note），比纯模板文案更富情境洞察。
        始终计算数值 regret，LLM 只负责解释，不负责计算。
    """

    if observation.my_action is None or observation.opponent_action is None:
        return ReflectionState(
            round_index=observation.round_index,
            average_regret_value=0.0,
            adaptation_note="本轮尚无完整动作结果，暂不计算 regret。",
        )

    coin_rollout = _coin_rollout_regret(observation) if observation.game_name == "COIN" else None
    coin_rollout_record: Optional[Dict[str, Any]] = None
    if coin_rollout is not None:
        regret, best_action, actual_payoff, best_payoff, coin_rollout_record = coin_rollout
    elif observation.my_history and observation.opponent_history:
        regret, best_action, actual_payoff, best_payoff = compute_average_regret(
            observation.game_name,
            observation.my_history,
            observation.opponent_history,
            observation.legal_actions,
        )
    else:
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

    if observation.game_name == "COIN" and coin_rollout_record is not None:
        if regret > 0:
            decision_diagnosis = (
                f"COIN rollout candidate {best_action} beat the current strategy by "
                f"{regret:.3f} average reward under the same seed; copy its state rule."
            )
        else:
            decision_diagnosis = "COIN rollout found no simple candidate better than the current strategy."
    elif observation.game_name == "COIN":
        decision_diagnosis = "COIN 是状态依赖环境，当前阶段未用固定矩阵计算 regret。"
    elif regret <= 0:
        if observation.game_name == "IPD" and best_action == "C":
            decision_diagnosis = "互惠合作轨迹无明显长期损失；不要把单步背叛收益误当成长期最优。"
        else:
            decision_diagnosis = "上一轮动作在观察到的对手动作下达到事后最优或无明显损失。"
    else:
        decision_diagnosis = (
            f"上一轮轨迹相比长期修正动作 {best_action} "
            f"损失 {regret:.3f}。"
        )

    # ----- LLM 增强反思（如果可用）-----
    # 使用 reflexion/reflection.md 提示词让 LLM 对已计算的 regret 和观察
    # 做自然语言情境解释，生成比模板文案更精准的反思信号。
    # 预先初始化 LLM 可能覆盖的变量，确保 mock 模式下这些变量仍有模板默认值
    code_diagnosis = f"上一轮策略代码: {previous_code_id or 'unknown'}。"
    regret_level = _classify_regret_level(regret)
    pattern_record = _diagnose_failure_patterns(observation, regret, best_action)
    failure_modes = pattern_record["failure_modes"]
    avoid_patterns = pattern_record["avoid_patterns"]
    encourage_patterns = pattern_record["encourage_patterns"]

    adaptation_note_template = (
        "Strategy generation 应保留低 regret 的互惠/防御行为；若 trajectory regret 上升，"
        "候选策略池中应包含能恢复合作、惩罚持续背叛并避免无故背叛触发报复的代码候选。"
    )
    if observation.game_name == "COIN" and coin_rollout_record is not None:
        adaptation_note_template = (
            f"Strategy generation should include COIN rollout candidate {best_action}: "
            "prioritize own coins, guard against opponent collection of our coins, "
            "and pursue opponent coins only when clearly closer."
        )
    adaptation_note = adaptation_note_template
    llm_reflection_available = False
    if llm_client is not None:
        try:
            from .prompt_builder import build_module_messages
            ref_context = {
                "game_name": observation.game_name,
                "observation_summary": observation.textual_summary or str(vars(observation)),
                "memory_summary": _build_reflection_summary(memory),
                "best_hypothesis": (
                    f"{best_hypothesis.hypothesis_id}: {best_hypothesis.text} "
                    f"(value={best_hypothesis.value:.3f})"
                    if best_hypothesis else "无可用假设"
                ),
                "computed_regret_record": str({
                    "regret_value": regret,
                    "regret_level": regret_level,
                    "best_response_action": best_action,
                    "actual_action": observation.my_action,
                    "opponent_action": observation.opponent_action,
                    "actual_payoff": actual_payoff,
                    "best_payoff": best_payoff,
                    "failure_modes": failure_modes,
                    "avoid_patterns": avoid_patterns,
                    "encourage_patterns": encourage_patterns,
                }),
                "previous_code_summary": f"code_id={previous_code_id or 'unknown'}",
            }
            ref_messages = build_module_messages(
                observation.game_name, "reflexion/reflection.md", ref_context
            )
            ref_response = llm_client.chat(ref_messages, temperature=0.3, max_tokens=800)
            import json, re
            ref_json = re.search(r"\{[\s\S]*\}", ref_response)
            if ref_json:
                ref_data = json.loads(ref_json.group(0))
                decision_diagnosis = ref_data.get("decision_diagnosis", decision_diagnosis)
                prediction_diagnosis = ref_data.get("prediction_diagnosis", prediction_diagnosis)
                code_diagnosis = ref_data.get("code_diagnosis", code_diagnosis)
                adaptation_note = ref_data.get("adaptation_note", adaptation_note)
                regret_level = str(ref_data.get("regret_level") or regret_level)
                failure_modes = list(ref_data.get("failure_modes") or failure_modes)
                avoid_patterns = list(ref_data.get("avoid_patterns") or avoid_patterns)
                encourage_patterns = list(ref_data.get("encourage_patterns") or encourage_patterns)
                llm_reflection_available = True
        except Exception as exc:
            print(f"    [Reflexion] LLM enhancement failed (using template): {exc}", flush=True)

    return ReflectionState(
        round_index=observation.round_index,
        regret_value=regret,
        average_regret_value=regret,
        best_response_action=best_action,
        actual_action=observation.my_action,
        opponent_action=observation.opponent_action,
        payoff_actual=actual_payoff,
        payoff_best_response=best_payoff,
        decision_diagnosis=decision_diagnosis,
        prediction_diagnosis=prediction_diagnosis,
        strategy_generation_diagnosis="检查上一轮候选策略池是否覆盖了反思信号指出的主要失败模式。",
        code_diagnosis=code_diagnosis,
        adaptation_note=adaptation_note,
        regret_level=regret_level,
        failure_modes=failure_modes,
        avoid_patterns=avoid_patterns,
        encourage_patterns=encourage_patterns,
        metadata={
            "memory_rounds": len(memory.observations) if memory else 0,
            "coin_rollout_regret": coin_rollout_record,
        },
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
        "computed_regret_level": reflection.regret_level,
        "failure_modes": reflection.failure_modes,
        "avoid_patterns": reflection.avoid_patterns,
        "encourage_patterns": reflection.encourage_patterns,
        "meaning": (
            "Regret is computed by code as the payoff gap between the best response "
            "to the observed opponent action and the action actually taken. A larger "
            "computed_regret_value means the previous strategy code lost more value "
            "relative to the hindsight best response."
        ),
    }
