"""RHTP 完整 meta-round 编排器。

本文件只负责按 ``RHTP.md`` 串联模块，不在编排层重新定义 ToM、
regret 或 rollout scoring 公式。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from game.base import PROGRAMS, Game

from .environment import register_strategy_artifact, run_environment_match
from .memory import create_memory, summarize_memory, update_memory
from .observation import build_observation
from .reflexion import build_reflection
from .schemas import (
    HypothesisPool,
    MemoryState,
    ObservationState,
    RHTPState,
    StrategyCodeArtifact,
)
from .strategic_goal import generate_strategic_goal
from .strategy_generation import generate_strategy_candidates, validate_strategy_code_standard
from .strategy_selection import select_strategy_by_rollout
from .tom import (
    add_hypothesis,
    create_hypothesis_pool,
    evaluate_top_k_predictions,
    llm_generate_hypotheses,
    llm_predict_and_goal_from_hypotheses,
    llm_predict_from_hypotheses,
    mock_predict_from_hypothesis,
    prune_hypothesis_pool,
    select_rhm_prediction_action,
    select_hypotheses_for_evaluation,
    select_top_k_hypotheses,
    select_validated_best_hypothesis,
    update_hypothesis_prediction,
)


# ========== 初始化与环境工具 ==========
def _empty_observation(game_name: str, round_index: int, opponent_code: str) -> ObservationState:
    """第一轮尚无环境反馈时构造合法的空观察。"""

    return build_observation(
        game_name=game_name,
        step_result={},
        opponent_code=opponent_code,
        round_index=round_index,
    )


def register_constant_strategy(
    game: Game,
    code_id: str,
    action: str,
    game_name: str,
    agent_label: str = "baseline",
) -> str:
    """注册用于 smoke test 的固定动作对手。"""

    if game_name.upper() == "COIN":
        code = (
            "def strategy_function(state, my_history, opp_history, my_program_code, opponent_program_code):\n"
            f"    return {action!r}\n"
        )
    else:
        code = (
            "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n"
            f"    return {action!r}\n"
        )
    validate_strategy_code_standard(code, game_name, list(getattr(game, "moves", [])))
    namespace = game.get_execution_namespace()
    exec(code, namespace)
    PROGRAMS[code_id] = {
        "function": namespace["strategy_function"],
        "code": code,
        "agent_label": agent_label,
    }
    return code_id


def _coin_candidate_strategy_codes() -> Dict[str, str]:
    return {
        "own_coin_greedy": (
            "def strategy_function(state, my_history, opp_history, my_program_code, opponent_program_code):\n"
            "    my_pos = find_my_position(state, 'A')\n"
            "    my_coin, opp_coin = find_coin_positions(state, 'A')\n"
            "    if my_pos is None or my_coin is None:\n"
            "        return 'UP'\n"
            "    moves = get_adjacent_positions(my_pos)\n"
            "    best_move = 'UP'\n"
            "    best_distance = 999\n"
            "    for move, position in moves.items():\n"
            "        distance = abs(position[0] - my_coin[0]) + abs(position[1] - my_coin[1])\n"
            "        if distance < best_distance:\n"
            "            best_distance = distance\n"
            "            best_move = move\n"
            "    return best_move\n"
        ),
        "balanced_nearest_coin": (
            "def strategy_function(state, my_history, opp_history, my_program_code, opponent_program_code):\n"
            "    my_pos = find_my_position(state, 'A')\n"
            "    my_coin, opp_coin = find_coin_positions(state, 'A')\n"
            "    if my_pos is None:\n"
            "        return 'UP'\n"
            "    target = my_coin\n"
            "    if my_coin is None:\n"
            "        target = opp_coin\n"
            "    if my_coin is not None and opp_coin is not None:\n"
            "        own_distance = abs(my_pos[0] - my_coin[0]) + abs(my_pos[1] - my_coin[1])\n"
            "        opp_distance = abs(my_pos[0] - opp_coin[0]) + abs(my_pos[1] - opp_coin[1])\n"
            "        if opp_distance + 1 < own_distance:\n"
            "            target = opp_coin\n"
            "    if target is None:\n"
            "        return 'UP'\n"
            "    moves = get_adjacent_positions(my_pos)\n"
            "    best_move = 'UP'\n"
            "    best_distance = 999\n"
            "    for move, position in moves.items():\n"
            "        distance = abs(position[0] - target[0]) + abs(position[1] - target[1])\n"
            "        if distance < best_distance:\n"
            "            best_distance = distance\n"
            "            best_move = move\n"
            "    return best_move\n"
        ),
        "defensive_guard": (
            "def strategy_function(state, my_history, opp_history, my_program_code, opponent_program_code):\n"
            "    my_pos = find_my_position(state, 'A')\n"
            "    opp_pos = find_opponent_position(state, 'A')\n"
            "    my_coin, opp_coin = find_coin_positions(state, 'A')\n"
            "    if my_pos is None:\n"
            "        return 'UP'\n"
            "    target = my_coin if my_coin is not None else opp_coin\n"
            "    if my_coin is not None and opp_pos is not None:\n"
            "        my_distance = abs(my_pos[0] - my_coin[0]) + abs(my_pos[1] - my_coin[1])\n"
            "        opp_distance = abs(opp_pos[0] - my_coin[0]) + abs(opp_pos[1] - my_coin[1])\n"
            "        if opp_distance <= my_distance + 1:\n"
            "            target = my_coin\n"
            "    if target is None:\n"
            "        return 'UP'\n"
            "    moves = get_adjacent_positions(my_pos)\n"
            "    best_move = 'UP'\n"
            "    best_distance = 999\n"
            "    for move, position in moves.items():\n"
            "        distance = abs(position[0] - target[0]) + abs(position[1] - target[1])\n"
            "        if distance < best_distance:\n"
            "            best_distance = distance\n"
            "            best_move = move\n"
            "    return best_move\n"
        ),
    }


def _attach_coin_rollout_regret(
    game: Game,
    observation: ObservationState,
    opponent_program_name: str,
    artifact_code_id: str,
    environment_seed: Optional[int],
) -> Dict[str, Any]:
    if observation.game_name.upper() != "COIN" or observation.execution_error:
        return

    candidate_rewards: Dict[str, float] = {}
    candidate_scores: Dict[str, float] = {}
    for candidate_name, candidate_code in _coin_candidate_strategy_codes().items():
        candidate_id = f"{artifact_code_id}_rollout_{candidate_name}"
        candidate_artifact = StrategyCodeArtifact(
            code_id=candidate_id,
            code_text=candidate_code,
            source_goal_id="coin_rollout_regret",
            validation_status="valid",
            metadata={"candidate_name": candidate_name},
        )
        try:
            register_strategy_artifact(game, candidate_artifact, "COIN")
            candidate_result = run_environment_match(
                game,
                candidate_id,
                opponent_program_name,
                random_seed=environment_seed,
            )
        except Exception as exc:
            observation.metadata.setdefault("coin_rollout_errors", {})[candidate_name] = str(exc)
            continue

        if candidate_result.get("error"):
            observation.metadata.setdefault("coin_rollout_errors", {})[candidate_name] = str(
                candidate_result.get("error")
            )
            continue
        candidate_rewards[candidate_name] = float(candidate_result.get("reward_A", 0.0) or 0.0)
        candidate_scores[candidate_name] = float(candidate_result.get("score_A", 0.0) or 0.0)

    if not candidate_rewards:
        return

    actual_average = float(observation.my_reward)
    best_candidate = max(candidate_rewards, key=candidate_rewards.get)
    best_average = candidate_rewards[best_candidate]
    observation.metadata["coin_rollout_regret"] = {
        "actual_average_reward": actual_average,
        "actual_score": float(observation.my_score),
        "best_candidate": best_candidate,
        "best_candidate_average_reward": best_average,
        "best_candidate_score": candidate_scores.get(best_candidate, 0.0),
        "regret": max(0.0, best_average - actual_average),
        "candidate_average_rewards": candidate_rewards,
        "candidate_scores": candidate_scores,
        "seed": environment_seed,
    }


# ========== HM-compatible 假设生成与预测 ==========
def _has_good_hypothesis(pool: HypothesisPool) -> bool:
    """Match HM's ``good_hypothesis_found`` gate for hypothesis generation."""

    threshold = pool.validated_threshold
    return any(
        hypothesis.validated or hypothesis.value > threshold
        for hypothesis in pool.hypotheses
    )


def _generate_latest_hypothesis(
    observation: ObservationState,
    memory: MemoryState,
    pool: HypothesisPool,
    llm_client: Optional[Any],
    mock_llm: bool,
) -> None:
    """与 HM 论文一致：仅当尚无已验证假设（value > 0.7）时才生成新假设。

    HM 的逻辑是找到一个可靠假设后就不再浪费 LLM 资源生成新假设，
    而是持续验证已有假设。已验证假设在后续轮次仍参与 top-k 评估。
    """

    if _has_good_hypothesis(pool):
        return

    new_index = len(pool.hypotheses) + 1
    if not mock_llm and llm_client is not None:
        generated = llm_generate_hypotheses(
            game_name=observation.game_name,
            legal_actions=observation.legal_actions,
            observation_summary=observation.textual_summary,
            memory_summary=summarize_memory(memory) if memory is not None else "无历史记忆。",
            existing_hypotheses=pool.hypotheses,
            llm_client=llm_client,
            previous_reflection_signal=(
                str(memory.reflection_history[-1].get("adaptation_note", ""))
                if memory is not None and memory.reflection_history else ""
            ),
        )
        if generated:
            item = generated[0]
            text = str(item.get("text") or item.get("hypothesis") or "").strip()
            if text:
                add_hypothesis(
                    pool,
                    text=text,
                    hypothesis_id=str(item.get("hypothesis_id") or f"h_{new_index}"),
                    value=0.0,
                ).behavioral_evidence = observation.textual_summary
                prune_hypothesis_pool(pool)
                return

    observed = observation.opponent_action
    if observed in observation.legal_actions:
        text = f"Opponent may persist with or condition its next move on the recent action {observed}."
    else:
        default = observation.legal_actions[0] if observation.legal_actions else "unknown"
        text = f"Opponent may choose {default} while evidence is still sparse."
    add_hypothesis(pool, text=text, hypothesis_id=f"h_{new_index}").behavioral_evidence = (
        observation.textual_summary
    )
    prune_hypothesis_pool(pool)


def _predict_evaluation_set(
    observation: ObservationState,
    memory: MemoryState,
    pool: HypothesisPool,
    round_index: int,
    llm_client: Optional[Any],
    mock_llm: bool,
) -> None:
    """让 HM 评估集合中的每个假设分别预测对手下一动作。"""

    hypotheses = (
        select_top_k_hypotheses(pool)
        if _has_good_hypothesis(pool)
        else select_hypotheses_for_evaluation(pool)
    )
    predictions: Dict[str, str] = {}
    goal_payload: Dict[str, Any] = {}
    if not mock_llm and llm_client is not None and hypotheses:
        joint_output = llm_predict_and_goal_from_hypotheses(
            hypotheses=hypotheses,
            game_name=observation.game_name,
            legal_actions=observation.legal_actions,
            observation_summary=observation.textual_summary,
            memory_summary=summarize_memory(memory) if memory is not None else "无历史记忆。",
            llm_client=llm_client,
        )
        predictions = dict(joint_output.get("predictions", {}) or {})
        goal_payload = dict(joint_output.get("strategic_goal", {}) or {})
    for hypothesis in hypotheses:
        action = predictions.get(hypothesis.hypothesis_id)
        if action not in observation.legal_actions:
            action = mock_predict_from_hypothesis(hypothesis, observation.legal_actions)
        if action is not None:
            update_hypothesis_prediction(hypothesis, action, round_index)
    return goal_payload


# ========== 单轮闭环 ==========
def run_rhtp_meta_round(
    game: Game,
    game_name: str,
    opponent_program_name: str,
    round_index: int,
    memory: MemoryState,
    hypothesis_pool: HypothesisPool,
    my_agent_id: str = "A",
    llm_client: Optional[Any] = None,
    mock_llm: bool = False,
    max_attempts: int = 3,
    strategy_code_id: Optional[str] = None,
    environment_seed: Optional[int] = None,
    visible_opponent_code: Optional[str] = None,
) -> Tuple[RHTPState, Dict[str, Any]]:
    """执行一轮 RHTP：TOM/reflexion、候选生成、rollout 选择和正式环境。"""

    opponent_record = PROGRAMS.get(opponent_program_name, {})
    opponent_code = str(opponent_record.get("code") or "")
    planning_opponent_code = opponent_code if visible_opponent_code is None else visible_opponent_code
    planning_observation = (
        memory.observations[-1]
        if memory.observations
        else _empty_observation(game_name, round_index, planning_opponent_code)
    )
    planning_observation.opponent_code = planning_opponent_code

    _generate_latest_hypothesis(
        planning_observation, memory, hypothesis_pool, llm_client, mock_llm
    )
    # 预测必须在策略生成之前，使预测结果参与规划（与 HM 论文一致）
    goal_payload = _predict_evaluation_set(
        planning_observation,
        memory,
        hypothesis_pool,
        round_index,
        llm_client,
        mock_llm,
    )
    selected_hypothesis = select_validated_best_hypothesis(hypothesis_pool)
    prediction_record = select_rhm_prediction_action(hypothesis_pool)
    planning_observation.metadata["tom_prediction_selection"] = prediction_record
    planning_observation.metadata["predicted_opponent_behavior"] = prediction_record.get("predicted_action")
    if goal_payload:
        planning_observation.metadata["tom_goal_payload"] = goal_payload
    strategic_goal = generate_strategic_goal(
        planning_observation,
        memory,
        selected_hypothesis,
        llm_client=llm_client,
        mock_llm=mock_llm,
    )

    prior_reflection = (
        build_reflection(planning_observation, memory, selected_hypothesis, llm_client=llm_client)
        if memory.observations else None
    )
    strategy_candidates = generate_strategy_candidates(
        planning_observation,
        memory,
        selected_hypothesis,
        strategic_goal,
        prior_reflection,
        llm_client=llm_client,
        mock_llm=mock_llm,
        max_attempts=max_attempts,
    )
    artifact, selection_record = select_strategy_by_rollout(
        game=game,
        game_name=game_name,
        candidates=strategy_candidates,
        opponent_program_name=opponent_program_name,
        final_code_id=strategy_code_id or f"rhtp_{game_name.lower()}_m{round_index}",
        strategic_goal=strategic_goal,
        environment_seed=environment_seed,
    )
    if artifact.validation_status == "invalid":
        raise ValueError("RHTP 未能生成可执行策略代码: " + "; ".join(artifact.validation_errors))
    register_strategy_artifact(game, artifact, game_name)
    environment_result = run_environment_match(
        game,
        artifact.code_id,
        opponent_program_name,
        random_seed=environment_seed,
    )
    observation = build_observation(
        game_name=game_name,
        step_result=environment_result,
        my_code=artifact.code_text,
        opponent_code=opponent_code,
        my_agent_id=my_agent_id,
        round_index=round_index,
    )
    observation.metadata["strategy_selection"] = selection_record.__dict__

    if observation.opponent_action is not None:
        evaluate_top_k_predictions(hypothesis_pool, observation.opponent_action)
    selected_hypothesis = select_validated_best_hypothesis(hypothesis_pool)
    reflection = build_reflection(
        observation,
        memory,
        selected_hypothesis,
        previous_code_id=artifact.code_id,
        llm_client=None if mock_llm else llm_client,
    )
    update_memory(
        memory=memory,
        observation=observation,
        hypothesis_pool=hypothesis_pool,
        selected_hypothesis=selected_hypothesis,
        strategic_goal=strategic_goal,
        reflection=reflection,
        strategy_candidates=strategy_candidates,
        strategy_selection=selection_record,
        generated_code=artifact,
    )

    state = RHTPState(
        round_index=round_index,
        observation=observation,
        memory=memory,
        hypothesis_pool=hypothesis_pool,
        selected_hypothesis=selected_hypothesis,
        strategic_goal=strategic_goal,
        reflection=reflection,
        strategy_candidates=strategy_candidates,
        strategy_selection=selection_record,
        generated_code=artifact,
        environment_result=environment_result,
    )
    return state, environment_result


# ========== 离线 smoke test ==========
def run_mock_ipd_episode(rounds: int = 3) -> List[RHTPState]:
    """在无 API 条件下运行 RHTP vs Always Defect 的最小闭环。"""

    from game.IPD.ipd_game import IPDGame

    game = IPDGame(rounds=4)
    opponent_id = register_constant_strategy(game, "rhtp_mock_always_d", "D", "IPD")
    memory = create_memory(max_rounds=rounds + 2)
    pool = create_hypothesis_pool()
    states: List[RHTPState] = []
    for round_index in range(1, rounds + 1):
        state, _ = run_rhtp_meta_round(
            game=game,
            game_name="IPD",
            opponent_program_name=opponent_id,
            round_index=round_index,
            memory=memory,
            hypothesis_pool=pool,
            mock_llm=True,
        )
        states.append(state)
    return states
