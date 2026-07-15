"""Configurable RHTP runner for module ablation experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from game.base import PROGRAMS, Game

from rhtp.ablation_experiment.ablation_strategy_generation import generate_ablation_candidates
from rhtp.environment import register_strategy_artifact, run_environment_match
from rhtp.memory import MemoryState, update_memory
from rhtp.observation import build_observation
from rhtp.reflexion import build_reflection
from rhtp.runner import (
    _empty_observation,
    _generate_latest_hypothesis,
    _predict_evaluation_set,
)
from rhtp.schemas import (
    HypothesisPool,
    RHTPState,
    StrategicGoal,
    StrategySelectionRecord,
)
from rhtp.strategic_goal import generate_strategic_goal
from rhtp.strategy_generation import build_strategy_artifact_from_candidate
from rhtp.strategy_selection import select_strategy_by_rollout
from rhtp.tom import (
    evaluate_top_k_predictions,
    select_rhm_prediction_action,
    select_validated_best_hypothesis,
)


@dataclass(frozen=True)
class AblationConfig:
    method_name: str
    use_tom: bool
    use_reflexion: bool
    use_mcp_head: bool
    use_rbps: bool

    @property
    def tom_input_present(self) -> bool:
        return self.use_tom

    @property
    def reflexion_input_present(self) -> bool:
        return self.use_reflexion

    @property
    def candidate_mode(self) -> str:
        return "pool" if self.use_mcp_head else "single"


ABLATION_CONFIGS: Dict[str, AblationConfig] = {
    "RHTP": AblationConfig("RHTP", True, True, True, True),
    "RHTP(-ToM)": AblationConfig("RHTP(-ToM)", False, True, True, True),
    "RHTP(-Reflexion)": AblationConfig("RHTP(-Reflexion)", True, False, True, True),
    "RHTP(-MCPG&RBPS)": AblationConfig("RHTP(-MCPG&RBPS)", True, True, False, False),
}


def config_for_method(method_name: str) -> AblationConfig:
    try:
        return ABLATION_CONFIGS[method_name]
    except KeyError as exc:
        raise ValueError(f"Unknown ablation method: {method_name}") from exc


def _ablated_goal(game_name: str, round_index: int) -> StrategicGoal:
    return StrategicGoal(
        goal_id=f"ablated_goal_{round_index}",
        source_hypothesis_id="ablated_tom",
        goal_text="ToM strategic goal Z is ablated for this variant.",
        metadata={"ablation": "tom"},
    )


def run_ablation_meta_round(
    game: Game,
    game_name: str,
    opponent_program_name: str,
    round_index: int,
    memory: MemoryState,
    hypothesis_pool: HypothesisPool,
    ablation_config: AblationConfig,
    my_agent_id: str = "A",
    llm_client: Optional[Any] = None,
    mock_llm: bool = False,
    max_attempts: int = 3,
    strategy_code_id: Optional[str] = None,
    environment_seed: Optional[int] = None,
    visible_opponent_code: Optional[str] = None,
) -> Tuple[RHTPState, Dict[str, Any]]:
    opponent_record = PROGRAMS.get(opponent_program_name, {})
    opponent_code = str(opponent_record.get("code") or "")
    planning_opponent_code = opponent_code if visible_opponent_code is None else visible_opponent_code
    planning_observation = (
        memory.observations[-1]
        if memory.observations
        else _empty_observation(game_name, round_index, planning_opponent_code)
    )
    planning_observation.opponent_code = planning_opponent_code
    planning_observation.metadata["ablation_method"] = ablation_config.method_name

    selected_hypothesis = None
    if ablation_config.use_tom:
        _generate_latest_hypothesis(planning_observation, memory, hypothesis_pool, llm_client, mock_llm)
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
    else:
        strategic_goal = _ablated_goal(game_name, round_index)
        planning_observation.metadata["tom_ablated"] = True

    prior_reflection = (
        build_reflection(planning_observation, memory, selected_hypothesis, llm_client=llm_client)
        if ablation_config.use_reflexion and memory.observations
        else None
    )

    strategy_candidates = generate_ablation_candidates(
        planning_observation,
        memory,
        selected_hypothesis if ablation_config.tom_input_present else None,
        strategic_goal if ablation_config.tom_input_present else None,
        prior_reflection if ablation_config.reflexion_input_present else None,
        llm_client=llm_client,
        mock_llm=mock_llm,
        max_attempts=max_attempts,
        include_tom=ablation_config.tom_input_present,
        include_reflexion=ablation_config.reflexion_input_present,
        candidate_mode=ablation_config.candidate_mode,
    )

    final_code_id = strategy_code_id or f"ablation_{game_name.lower()}_m{round_index}"
    if ablation_config.use_rbps:
        artifact, selection_record = select_strategy_by_rollout(
            game=game,
            game_name=game_name,
            candidates=strategy_candidates,
            opponent_program_name=opponent_program_name,
            final_code_id=final_code_id,
            strategic_goal=strategic_goal,
            environment_seed=environment_seed,
        )
    else:
        selected_candidate = next(
            (candidate for candidate in strategy_candidates if candidate.validation_status == "valid"),
            strategy_candidates[0],
        )
        artifact = build_strategy_artifact_from_candidate(
            final_code_id,
            selected_candidate,
            strategic_goal,
            metadata={"direct_execution": True, "ablation": "MCPG&RBPS"},
        )
        selection_record = StrategySelectionRecord(
            selected_candidate_id=selected_candidate.candidate_id,
            selected_code_id=final_code_id,
            selection_reason="MCPG and RBPS are ablated; directly executed the single candidate.",
            selection_confidence=1.0,
        )

    if artifact.validation_status == "invalid":
        raise ValueError("Ablation RHTP could not produce executable strategy code: " + "; ".join(artifact.validation_errors))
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
    observation.metadata["ablation"] = {
        "method": ablation_config.method_name,
        "use_tom": ablation_config.use_tom,
        "use_reflexion": ablation_config.use_reflexion,
        "use_mcp_head": ablation_config.use_mcp_head,
        "use_rbps": ablation_config.use_rbps,
    }
    observation.metadata["strategy_selection"] = selection_record.__dict__

    if ablation_config.use_tom and observation.opponent_action is not None:
        evaluate_top_k_predictions(hypothesis_pool, observation.opponent_action)
        selected_hypothesis = select_validated_best_hypothesis(hypothesis_pool)

    reflection = (
        build_reflection(
            observation,
            memory,
            selected_hypothesis,
            previous_code_id=artifact.code_id,
            llm_client=None if mock_llm else llm_client,
        )
        if ablation_config.use_reflexion
        else None
    )

    update_memory(
        memory=memory,
        observation=observation,
        hypothesis_pool=hypothesis_pool if ablation_config.use_tom else None,
        selected_hypothesis=selected_hypothesis if ablation_config.use_tom else None,
        strategic_goal=strategic_goal if ablation_config.use_tom else None,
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
        selected_hypothesis=selected_hypothesis if ablation_config.use_tom else None,
        strategic_goal=strategic_goal if ablation_config.use_tom else None,
        reflection=reflection,
        strategy_candidates=strategy_candidates,
        strategy_selection=selection_record,
        generated_code=artifact,
        environment_result=environment_result,
    )
    return state, environment_result

