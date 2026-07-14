"""Strategy selection by local shadow rollout.

该模块只在本地影子环境中评估候选策略，不写入正式实验 reward。
当前 RHTP.md 规定 scoring 直接看平均收益，因此这里不把 regret 或
variance 混入分数。
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

from game.base import Game

from .environment import register_strategy_artifact, run_environment_match
from .schemas import StrategyCandidate, StrategyCodeArtifact, StrategySelectionRecord
from .strategy_generation import build_strategy_artifact_from_candidate


def _candidate_rollout_seeds(environment_seed: Optional[int], count: int = 1) -> List[Optional[int]]:
    """构造 shadow rollout seeds；默认只用一个 paired seed，降低额外开销。"""

    if count <= 1:
        return [environment_seed]
    base = int(environment_seed or 0)
    return [base + 7919 * idx for idx in range(count)]


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else float("-inf")


def select_strategy_by_rollout(
    game: Game,
    game_name: str,
    candidates: List[StrategyCandidate],
    opponent_program_name: str,
    final_code_id: str,
    strategic_goal,
    environment_seed: Optional[int] = None,
    rollout_seed_count: int = 1,
) -> Tuple[StrategyCodeArtifact, StrategySelectionRecord]:
    """对候选策略做本地 shadow rollout，并返回平均收益最高者。

    Args:
        game: 当前博弈环境实例。
        game_name: IPD/IRPS/IBS/COIN。
        candidates: strategy generation 输出的固定 6 个候选。
        opponent_program_name: 当前对手在 PROGRAMS 中的注册名。
        final_code_id: 最终正式环境要使用的 code id。
        strategic_goal: 当前策略目标，用于最终 artifact 追踪。
        environment_seed: 与正式环境配对的 seed；shadow rollout 不写日志。
        rollout_seed_count: 每个候选本地试跑次数，默认 1 以控制成本。
    """

    seeds = _candidate_rollout_seeds(environment_seed, rollout_seed_count)
    record = StrategySelectionRecord()
    candidate_by_id = {candidate.candidate_id: candidate for candidate in candidates}

    for candidate in candidates:
        if candidate.validation_status != "valid":
            record.eliminated_candidates[candidate.candidate_id] = "; ".join(candidate.validation_errors) or "invalid candidate"
            continue

        temp_code_id = f"{final_code_id}__shadow__{candidate.candidate_id}"
        temp_artifact = build_strategy_artifact_from_candidate(
            temp_code_id,
            candidate,
            strategic_goal,
            metadata={"shadow_rollout": True},
        )

        try:
            register_strategy_artifact(game, temp_artifact, game_name)
        except Exception as exc:
            record.eliminated_candidates[candidate.candidate_id] = f"registration failed: {exc}"
            continue

        rewards: List[float] = []
        totals: List[float] = []
        for seed in seeds:
            try:
                result = run_environment_match(game, temp_code_id, opponent_program_name, random_seed=seed)
            except Exception as exc:
                record.eliminated_candidates[candidate.candidate_id] = f"rollout failed: {exc}"
                rewards = []
                break
            if result.get("error"):
                record.eliminated_candidates[candidate.candidate_id] = str(result.get("error"))
                rewards = []
                break
            rewards.append(float(result.get("reward_A", 0.0) or 0.0))
            totals.append(float(result.get("score_A", 0.0) or 0.0))

        if not rewards:
            continue
        mean_reward = _mean(rewards)
        total_reward = _mean(totals)
        record.rollout_mean_rewards[candidate.candidate_id] = mean_reward
        record.rollout_total_rewards[candidate.candidate_id] = total_reward
        record.rollout_min_rewards[candidate.candidate_id] = min(rewards)
        record.rollout_scores[candidate.candidate_id] = mean_reward

    if not record.rollout_scores:
        fallback = next((candidate for candidate in candidates if candidate.validation_status == "valid"), candidates[0])
        artifact = build_strategy_artifact_from_candidate(
            final_code_id,
            fallback,
            strategic_goal,
            metadata={"selection_fallback": "no_valid_rollout"},
        )
        record.selected_candidate_id = fallback.candidate_id
        record.selected_code_id = final_code_id
        record.selection_reason = "No candidate produced a valid rollout; selected first valid candidate as fallback."
        return artifact, record

    # 主评分规则：直接选择平均 reward 最高的候选。
    selected_id = max(record.rollout_scores, key=record.rollout_scores.get)
    selected = candidate_by_id[selected_id]
    artifact = build_strategy_artifact_from_candidate(
        final_code_id,
        selected,
        strategic_goal,
        metadata={
            "selection_score": record.rollout_scores[selected_id],
            "selection_rollout_scores": dict(record.rollout_scores),
        },
    )
    record.selected_candidate_id = selected_id
    record.selected_code_id = final_code_id
    record.expected_reward = record.rollout_scores[selected_id]
    record.selection_confidence = 1.0
    record.selection_reason = "Selected the candidate with the highest local rollout mean reward."
    return artifact, record
