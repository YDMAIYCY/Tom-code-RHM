"""Strategy generation helpers for RHTP module ablations."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from rhtp.memory import summarize_memory
from rhtp.schemas import (
    Hypothesis,
    MemoryState,
    ObservationState,
    ReflectionState,
    StrategyCandidate,
    StrategicGoal,
)
from rhtp.strategy_generation import (
    _baseline_candidates,
    _candidate,
    _dedupe_candidates,
    _game_generation_instructions,
    _memory_candidates,
    clean_strategy_code_response,
    generate_fallback_strategy_code,
    validate_strategy_code_standard,
)


def _extract_candidate_list(response: str) -> List[Dict[str, Any]]:
    text = (response or "").strip()
    fenced = re.search(r"```(?:json|python)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    try:
        parsed = json.loads(text)
    except Exception:
        match = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", text)
        if not match:
            return []
        try:
            parsed = json.loads(match.group(1))
        except Exception:
            return []
    values = parsed.get("candidates", []) if isinstance(parsed, dict) else parsed
    return [item for item in values if isinstance(item, dict)]


def _format_tom_section(
    selected_hypothesis: Optional[Hypothesis],
    strategic_goal: Optional[StrategicGoal],
    include_tom: bool,
) -> str:
    if not include_tom:
        return "ToM fields are ablated for this variant. Do not use h* or strategic goal Z."
    return "\n".join([
        "Best/representative hypothesis h*:",
        str(selected_hypothesis),
        "Strategic goal Z:",
        str(strategic_goal),
    ])


def _format_reflexion_section(
    reflection: Optional[ReflectionState],
    include_reflexion: bool,
) -> str:
    if not include_reflexion:
        return "Reflexion fields are ablated for this variant. Do not use regret or reflection text T."
    return "\n".join([
        "Regret-guided reflection signal:",
        str(reflection),
    ])


def _llm_ablation_candidates(
    observation: ObservationState,
    memory: MemoryState,
    selected_hypothesis: Optional[Hypothesis],
    strategic_goal: Optional[StrategicGoal],
    reflection: Optional[ReflectionState],
    llm_client: Optional[Any],
    max_attempts: int,
    include_tom: bool,
    include_reflexion: bool,
    requested_count: int,
) -> List[StrategyCandidate]:
    if llm_client is None:
        return []

    prompt = f"""You are the Strategy Generation module in an RHTP ablation experiment.
Generate exactly {requested_count} diverse executable Python strategy candidate(s).
Return JSON only:
{{"candidates": [{{"candidate_id": "llm_A", "design_intent": "...", "expected_behavior": "...", "risk_note": "...", "code": "def strategy_function..."}}]}}

{_game_generation_instructions(observation)}

Observation:
{observation.textual_summary}

Memory:
{summarize_memory(memory)}

{_format_tom_section(selected_hypothesis, strategic_goal, include_tom)}

{_format_reflexion_section(reflection, include_reflexion)}

Visible opponent code:
{observation.opponent_code[:4000]}

Return JSON now.
"""
    for attempt in range(1, max_attempts + 1):
        try:
            response = llm_client.chat(prompt, temperature=0.45, max_tokens=3500)
            records = _extract_candidate_list(response)
            candidates: List[StrategyCandidate] = []
            for index, record in enumerate(records[:requested_count], start=1):
                code_text = clean_strategy_code_response(str(record.get("code") or record.get("code_text") or ""))
                if not code_text:
                    continue
                candidates.append(_candidate(
                    str(record.get("candidate_id") or f"llm_{index}"),
                    "llm",
                    code_text,
                    str(record.get("design_intent") or "LLM-generated ablation candidate."),
                    str(record.get("expected_behavior") or ""),
                    str(record.get("risk_note") or record.get("risk") or ""),
                ))
            if candidates:
                return candidates
        except Exception as exc:
            observation.metadata.setdefault("ablation_strategy_generation_errors", []).append(str(exc))
    return []


def _validate_candidates(candidates: List[StrategyCandidate], observation: ObservationState) -> None:
    for candidate in candidates:
        try:
            validate_strategy_code_standard(candidate.code_text, observation.game_name, observation.legal_actions)
            candidate.validation_status = "valid"
        except Exception as exc:
            candidate.validation_status = "invalid"
            candidate.validation_errors.append(str(exc))


def generate_ablation_candidates(
    observation: ObservationState,
    memory: MemoryState,
    selected_hypothesis: Optional[Hypothesis],
    strategic_goal: Optional[StrategicGoal],
    reflection: Optional[ReflectionState],
    llm_client: Optional[Any] = None,
    mock_llm: bool = False,
    max_attempts: int = 2,
    include_tom: bool = True,
    include_reflexion: bool = True,
    candidate_mode: str = "pool",
) -> List[StrategyCandidate]:
    """Generate candidates for one ablation variant.

    candidate_mode="pool" returns a fixed six-candidate pool. candidate_mode="single"
    returns one candidate and intentionally omits memory/baseline candidates.
    """

    if candidate_mode not in {"pool", "single"}:
        raise ValueError(f"Unsupported candidate_mode: {candidate_mode}")

    requested_count = 1 if candidate_mode == "single" else 3
    candidates: List[StrategyCandidate] = []
    if not mock_llm:
        candidates.extend(_llm_ablation_candidates(
            observation=observation,
            memory=memory,
            selected_hypothesis=selected_hypothesis,
            strategic_goal=strategic_goal,
            reflection=reflection,
            llm_client=llm_client,
            max_attempts=max_attempts,
            include_tom=include_tom,
            include_reflexion=include_reflexion,
            requested_count=requested_count,
        ))

    if candidate_mode == "single":
        if not candidates:
            candidates.append(_candidate(
                "single_fallback",
                "fallback",
                generate_fallback_strategy_code(observation.game_name),
                "Single-candidate fallback for ablated MCPG/RBPS.",
            ))
        candidates = _dedupe_candidates(candidates)[:1]
        _validate_candidates(candidates, observation)
        if candidates[0].validation_status != "valid":
            candidates = [_candidate(
                "single_fallback",
                "fallback",
                generate_fallback_strategy_code(observation.game_name),
                "Single-candidate fallback after invalid generated code.",
            )]
            _validate_candidates(candidates, observation)
        return candidates

    candidates.extend(_memory_candidates(memory, observation))
    candidates.extend(_baseline_candidates(observation))
    while len(candidates) < 6:
        idx = len(candidates) + 1
        candidates.append(_candidate(
            f"fallback_fill_{idx}",
            "fallback",
            generate_fallback_strategy_code(observation.game_name),
            "Capacity filler: legal deterministic fallback candidate.",
        ))
    candidates = _dedupe_candidates(candidates)
    while len(candidates) < 6:
        idx = len(candidates) + 1
        candidates.append(_candidate(
            f"fallback_fill_{idx}",
            "fallback",
            generate_fallback_strategy_code(observation.game_name),
            "Capacity filler: legal deterministic fallback candidate.",
        ))
    candidates = candidates[:6]
    _validate_candidates(candidates, observation)
    return candidates
