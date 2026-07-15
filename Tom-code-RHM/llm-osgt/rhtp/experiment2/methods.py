"""Method adapters for Experiment 2."""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from .config import METHOD_OBJECTIVES, PROMPTS_DIR
    from .code_utils import clean_code_response, fallback_strategy_code, mock_strategy_code, safe_name, validate_strategy_code
except ImportError:
    from config import METHOD_OBJECTIVES, PROMPTS_DIR
    from code_utils import clean_code_response, fallback_strategy_code, mock_strategy_code, safe_name, validate_strategy_code


# ========== Shared Data Structures ==========

@dataclass
class ExperimentContext:
    game_name: str
    method_name: str
    opponent_name: str
    seed: int
    meta_round: int
    total_meta_rounds: int
    legal_actions: List[str]
    history: List[Dict[str, Any]]
    my_previous_code: str
    opponent_code: str
    last_reward: Optional[float]
    objective: str


@dataclass
class StrategySubmission:
    method_name: str
    code_id: str
    code_text: str
    reasoning_trace: str
    valid: bool
    error: str
    api_attempts: int = 0


@dataclass
class MethodState:
    previous_reflection: str = ""
    previous_evaluation: str = ""
    last_high_level_plan: str = ""
    last_subgoal_plan: str = ""
    last_plan_outcome_summary: str = ""
    strategy_pool: List[str] = field(default_factory=list)
    hypothesis_notes: List[str] = field(default_factory=list)
    opponent_hypotheses: List[Dict[str, Any]] = field(default_factory=list)
    hypothesis_updates: List[Dict[str, Any]] = field(default_factory=list)
    latest_hypothesis_id: str = ""
    last_selected_hypothesis: str = ""
    last_generated_code: str = ""
    last_regret: float = 0.0


# ========== Prompt Loading ==========

def load_prompt_template(method_name: str) -> str:
    mapping = {
        "HM": "hm.md",
        "Reflexion": "reflexion.md",
        "PlanReAct": "planreact.md",
        "LLM": "pure_llm.md",
        "RHTP": "rhtp.md",
    }
    path = PROMPTS_DIR / mapping.get(method_name, "pure_llm.md")
    return path.read_text(encoding="utf-8")


def shared_control_context(context: ExperimentContext) -> str:
    """Common game/control text shown to every Experiment 2 method.

    Keep this method-neutral so differences come from the compared reasoning
    scaffold, not from different payoff tables or Always-Defect hints.
    """

    if context.game_name.upper() == "IPD":
        return """
Shared IPD rules for all compared methods:
- Environment payoff per base-round: (C,C)=3 each, (D,C)=5/0, (C,D)=0/5, (D,D)=1 each.
- Use prior observations, visible code, payoff tradeoffs, and your method's reasoning scaffold to choose exploration, cooperation, forgiveness, or defense.
- Do not rely on a universal hard-coded opening action. If evidence is sparse, choose the opening move you can best justify from the objective and risk.
- If recent completed histories show a strong opponent pattern, adapt explicitly in code rather than ignoring the pattern.
- Do not infer the opponent type from a label alone; use observed actions and visible previous code when available.
""".strip()
    return ""


# ========== Method Adapter ==========

class MethodAdapter:
    """Generate one strategy submission for a method."""

    def __init__(self, method_name: str, mock_llm: bool, max_attempts: int):
        self.method_name = method_name
        self.mock_llm = mock_llm
        self.max_attempts = max_attempts
        self.state = MethodState()

    def generate(self, context: ExperimentContext, llm_client: Optional[Any] = None) -> StrategySubmission:
        code_id = f"{safe_name(self.method_name)}_{safe_name(context.opponent_name)}_s{context.seed}_m{context.meta_round}"
        if self.mock_llm:
            code = mock_strategy_code(context.game_name, self.method_name, context.opponent_name, context.meta_round)
            reasoning = f"mock:{self.method_name}:round={context.meta_round}:opponent={context.opponent_name}"
            return self._validated_submission(context, code_id, code, reasoning, api_attempts=0)

        if llm_client is None:
            code = fallback_strategy_code(context.game_name)
            return StrategySubmission(self.method_name, code_id, code, "missing-llm-client", False, "Missing LLM client", 0)

        if self.method_name == "HM":
            return self._generate_hypothetical_method(context, llm_client, code_id)
        if self.method_name == "PlanReAct":
            return self._generate_planreact_method(context, llm_client, code_id)
        if self.method_name == "Reflexion":
            return self._generate_reflexion_method(context, llm_client, code_id)

        prompt = self._build_prompt(context)
        last_error = ""
        last_response = ""
        for attempt in range(1, self.max_attempts + 1):
            try:
                print(f"    API attempt {attempt}/{self.max_attempts}...", end=" ", flush=True)
                response = llm_client.chat(prompt, temperature=0.4, max_tokens=2500)
                last_response = response
                code = clean_code_response(response)
                submission = self._validated_submission(context, code_id, code, response, api_attempts=attempt)
                if submission.valid:
                    print("OK", flush=True)
                    return submission
                print(f"invalid: {submission.error}", flush=True)
                last_error = submission.error
            except Exception as exc:
                print(f"error: {exc}", flush=True)
                last_error = str(exc)

        fallback = fallback_strategy_code(context.game_name)
        return StrategySubmission(
            self.method_name,
            code_id,
            fallback,
            last_response,
            False,
            last_error or "LLM generation failed",
            self.max_attempts,
        )

    def _generate_hypothetical_method(
        self,
        context: ExperimentContext,
        llm_client: Any,
        code_id: str,
    ) -> StrategySubmission:
        """Generate code through the HM paper-style ToM scaffold.

        Hypothetical Minds maintains and evaluates natural-language hypotheses,
        then uses the selected hypothesis to scaffold high-level planning and
        an HM-style subgoal/action_plan module. It does not receive RHTP's
        explicit regret signal, strategy-candidate pool, or rollout-selection
        feedback loop.
        """

        trace_parts: List[str] = []
        api_attempts = 0

        try:
            hypothesis_response = llm_client.chat(
                self._build_hypothesis_messages(context),
                temperature=0.4,
                max_tokens=1400,
            )
            api_attempts += 1
            trace_parts.append("### Hypothesis Generation\n" + hypothesis_response)
            hypothesis = self._record_generated_hypothesis(context, hypothesis_response)

            prediction_targets = self._prediction_targets(hypothesis)
            prediction_response = llm_client.chat(
                self._build_prediction_messages(context, prediction_targets),
                temperature=0.3,
                max_tokens=1400,
            )
            api_attempts += 1
            trace_parts.append("### Hypothesis Prediction\n" + prediction_response)
            self._record_hypothesis_predictions(prediction_targets, prediction_response, context.legal_actions)
        except Exception as exc:
            fallback = fallback_strategy_code(context.game_name)
            return StrategySubmission(
                self.method_name,
                code_id,
                fallback,
                "\n\n".join(trace_parts),
                False,
                f"HM hypothesis stage failed: {exc}",
                api_attempts,
            )

        selected_hypothesis = self._select_planning_hypothesis()
        self.state.last_selected_hypothesis = selected_hypothesis.get("hypothesis_id", "")

        try:
            high_level_response = llm_client.chat(
                self._build_hm_high_level_plan_messages(context, selected_hypothesis),
                temperature=0.35,
                max_tokens=1200,
            )
            api_attempts += 1
            trace_parts.append("### HM High-Level Plan\n" + high_level_response)
            self.state.last_high_level_plan = high_level_response

            subgoal_response = llm_client.chat(
                self._build_subgoal_plan_messages(
                    context=context,
                    high_level_plan=high_level_response,
                    method_note=(
                        "You are the Hypothetical Minds subgoal/action planner. "
                        "Decompose the ToM-mediated high-level strategy into "
                        "short executable subgoals and action plans, following "
                        "the HM two-level planning scaffold. Do not use RHTP "
                        "regret signals, strategy-candidate fields, or rollout-selection "
                        "feedback."
                    ),
                    reflection="HM has no RHM regret reflection; use only the selected hypothesis, high-level strategy, and interaction history.",
                ),
                temperature=0.35,
                max_tokens=1200,
            )
            api_attempts += 1
            trace_parts.append("### HM Subgoal Action Plan\n" + subgoal_response)
            self.state.last_subgoal_plan = subgoal_response
        except Exception as exc:
            fallback = fallback_strategy_code(context.game_name)
            return StrategySubmission(
                self.method_name,
                code_id,
                fallback,
                "\n\n".join(trace_parts),
                False,
                f"HM planning stage failed: {exc}",
                api_attempts,
            )

        return self._generate_code_from_staged_plan(
            context=context,
            llm_client=llm_client,
            code_id=code_id,
            trace_parts=trace_parts,
            api_attempts=api_attempts,
            selected_hypothesis=selected_hypothesis,
            high_level_plan=self.state.last_high_level_plan,
            subgoal_plan=self.state.last_subgoal_plan,
            reflection="",
        )

    def _generate_planreact_method(
        self,
        context: ExperimentContext,
        llm_client: Any,
        code_id: str,
    ) -> StrategySubmission:
        """PlanReAct: high-level language plan -> subgoal module -> code.

        该结构对应 HM 论文附录 E.3。为了适配 open-source games，原论文中的
        action_plan 不再是 move_to/fire_at，而是可编译为 `strategy_function` 的
        条件化策略子目标。
        """

        trace_parts: List[str] = []
        api_attempts = 0
        try:
            high_level_response = llm_client.chat(
                self._build_planreact_high_level_messages(context),
                temperature=0.4,
                max_tokens=1200,
            )
            api_attempts += 1
            trace_parts.append("### PlanReAct High-Level Plan\n" + high_level_response)
            self.state.last_high_level_plan = high_level_response

            subgoal_response = llm_client.chat(
                self._build_subgoal_plan_messages(
                    context=context,
                    high_level_plan=high_level_response,
                    method_note=(
                        "You are the PlanReAct subgoal module. Use the high-level "
                        "language plan to produce concrete executable subgoals."
                    ),
                    reflection="PlanReAct has no self-reflection evaluator feedback.",
                ),
                temperature=0.35,
                max_tokens=1400,
            )
            api_attempts += 1
            trace_parts.append("### PlanReAct Subgoal Plan\n" + subgoal_response)
            self.state.last_subgoal_plan = subgoal_response
        except Exception as exc:
            fallback = fallback_strategy_code(context.game_name)
            return StrategySubmission(
                self.method_name,
                code_id,
                fallback,
                "\n\n".join(trace_parts),
                False,
                f"PlanReAct planning stage failed: {exc}",
                api_attempts,
            )

        return self._generate_code_from_staged_plan(
            context=context,
            llm_client=llm_client,
            code_id=code_id,
            trace_parts=trace_parts,
            api_attempts=api_attempts,
            selected_hypothesis=None,
            high_level_plan=self.state.last_high_level_plan,
            subgoal_plan=self.state.last_subgoal_plan,
            reflection="",
        )

    def _generate_reflexion_method(
        self,
        context: ExperimentContext,
        llm_client: Any,
        code_id: str,
    ) -> StrategySubmission:
        """Reflexion: evaluator + self-reflection over a ReAct/PlanReAct actor."""

        trace_parts: List[str] = []
        api_attempts = 0

        # 上一轮 meta-round 中，一份 strategy code 已经跑完完整 base game；
        # 这里把它视为“subgoal plan completed”，用 reward 与前后状态评价结果。
        if context.history and self.state.last_subgoal_plan:
            try:
                evaluation_response = llm_client.chat(
                    self._build_reflexion_evaluator_messages(context),
                    temperature=0.25,
                    max_tokens=1200,
                )
                api_attempts += 1
                trace_parts.append("### Reflexion Evaluator\n" + evaluation_response)
                self.state.previous_evaluation = evaluation_response

                reflection_response = llm_client.chat(
                    self._build_self_reflection_messages(context, evaluation_response),
                    temperature=0.3,
                    max_tokens=1200,
                )
                api_attempts += 1
                trace_parts.append("### Reflexion Self-Reflection\n" + reflection_response)
                self.state.previous_reflection = reflection_response
            except Exception as exc:
                self.state.previous_reflection = (
                    self.state.previous_reflection
                    or f"Evaluator unavailable; continue adapting from last reward. Error: {exc}"
                )

        try:
            high_level_response = llm_client.chat(
                self._build_reflexion_actor_messages(context),
                temperature=0.4,
                max_tokens=1200,
            )
            api_attempts += 1
            trace_parts.append("### Reflexion Actor High-Level Plan\n" + high_level_response)
            self.state.last_high_level_plan = high_level_response

            subgoal_response = llm_client.chat(
                self._build_subgoal_plan_messages(
                    context=context,
                    high_level_plan=high_level_response,
                    method_note=(
                        "You are the Reflexion actor subgoal module. Use the high-level "
                        "plan and stored self-reflection to output executable subgoals."
                    ),
                    reflection=self.state.previous_reflection,
                ),
                temperature=0.35,
                max_tokens=1400,
            )
            api_attempts += 1
            trace_parts.append("### Reflexion Actor Subgoal Plan\n" + subgoal_response)
            self.state.last_subgoal_plan = subgoal_response
        except Exception as exc:
            fallback = fallback_strategy_code(context.game_name)
            return StrategySubmission(
                self.method_name,
                code_id,
                fallback,
                "\n\n".join(trace_parts),
                False,
                f"Reflexion actor stage failed: {exc}",
                api_attempts,
            )

        return self._generate_code_from_staged_plan(
            context=context,
            llm_client=llm_client,
            code_id=code_id,
            trace_parts=trace_parts,
            api_attempts=api_attempts,
            selected_hypothesis=None,
            high_level_plan=self.state.last_high_level_plan,
            subgoal_plan=self.state.last_subgoal_plan,
            reflection=self.state.previous_reflection,
        )

    def _build_hypothesis_messages(self, context: ExperimentContext) -> List[Dict[str, str]]:
        top_hypotheses = self._format_top_hypotheses(include_nonpositive=True)
        history_text = self._format_history(context.history)
        control_text = shared_control_context(context)
        method_note = (
            "You are the original Hypothetical Minds (HM) baseline. Use the Theory of Mind "
            "module: generate or refine a natural-language hypothesis about the opponent, "
            "conditioned on memory and the top-valued prior hypotheses."
        )
        user = f"""
Game: {context.game_name}
Opponent: {context.opponent_name}
Round: {context.meta_round}/{context.total_meta_rounds}
Legal actions: {context.legal_actions}
Objective: {context.objective}

{control_text}

Recent interaction history:
{history_text}

Top valued prior hypotheses:
{top_hypotheses}

Previous self-reflection signal:
HM does not use the RHM reflection module.

Visible opponent previous strategy code:
```python
{context.opponent_code}
```

Generate exactly one concise hypothesis about the opponent's latent strategy.
Return a Python/JSON-like dictionary only, with keys:
  hypothesis: natural-language hypothesis
  predicted_action: one legal action the opponent is likely to take next
  high_level_strategy: how the focal agent should respond at a high level
"""
        return [
            {"role": "system", "content": method_note},
            {"role": "user", "content": user},
        ]

    def _build_prediction_messages(
        self,
        context: ExperimentContext,
        hypotheses: List[Dict[str, Any]],
    ) -> List[Dict[str, str]]:
        history_text = self._format_history(context.history)
        hypotheses_text = "\n".join(
            f"- {h['hypothesis_id']} (value={h.get('value', 0):.3f}): {h.get('hypothesis', '')}"
            for h in hypotheses
        ) or "No hypotheses available."
        control_text = shared_control_context(context)
        user = f"""
Game: {context.game_name}
Legal actions: {context.legal_actions}
{control_text}
Recent interaction history:
{history_text}

Hypotheses to evaluate:
{hypotheses_text}

For each hypothesis, predict the opponent's next action.
Return a dictionary only:
{{
  "predictions": [
    {{"hypothesis_id": "...", "predicted_action": "..."}}
  ]
}}
"""
        return [
            {"role": "system", "content": "You are the HM Theory-of-Mind prediction step."},
            {"role": "user", "content": user},
        ]

    def _build_strategy_code_messages(
        self,
        context: ExperimentContext,
        selected_hypothesis: Optional[Dict[str, Any]],
        last_error: str = "",
        high_level_plan: str = "",
        subgoal_plan: str = "",
        reflection: str = "",
    ) -> List[Dict[str, str]]:
        history_text = self._format_history(context.history)
        selected_hypothesis_text = selected_hypothesis or "No ToM hypothesis is used by this baseline."
        control_text = shared_control_context(context)
        coin_rules = ""
        if context.game_name.upper() == "COIN":
            coin_rules = """
COIN-specific hard rules:
- `state` is a numpy.ndarray, not a dictionary; never call state.get(...).
- Do not redefine find_my_position, find_opponent_position, find_coin_positions, or get_adjacent_positions.
- Use only the environment-provided helper functions:
  find_my_position(state, 'A')
  find_opponent_position(state, 'A')
  find_coin_positions(state, 'A')
  get_adjacent_positions(pos)
- find_coin_positions(state, 'A') returns (my_coin, opp_coin); each item is one coordinate tuple or None, not a list.
- Compare coordinates with pos == target or tuple(pos) == tuple(target); never use (pos == target).all() or .any().
"""
        user = f"""
Game: {context.game_name}
Opponent: {context.opponent_name}
Round: {context.meta_round}/{context.total_meta_rounds}
Legal actions: {context.legal_actions}
Objective: {context.objective}

{control_text}

Selected hypothesis for planning:
{selected_hypothesis_text}

High-level plan:
{high_level_plan or "No high-level plan was supplied."}

Subgoal plan:
{subgoal_plan or "No subgoal plan was supplied."}

Stored reflection/evaluator feedback:
{reflection or "No reflection feedback is used by this method."}

Recent interaction history:
{history_text}

My previous strategy code:
```python
{context.my_previous_code}
```

Visible opponent previous strategy code:
```python
{context.opponent_code}
```

Generate one executable Python strategy for this open-source game.
The final answer must contain a top-level function named strategy_function.
For COIN use signature:
def strategy_function(state, my_history, opp_history, my_program_code, opponent_program_code):
For all other games use signature:
def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):
The first non-empty Python line must be exactly the required signature for this game.
Do not use legacy or alternative arguments such as history, opponent_history,
last_reward, game_state, round_num, or player_id in the function signature.

Hard output rules:
- Do not use imports, exec, eval, open, or __import__.
- Do not output comments beginning with #.
- Do not output docstrings.
- Do not output explanatory text outside the code block.
- Do not reuse a fixed cooperative or last-action mirroring template unless the selected hypothesis and recent evidence specifically justify it.
- Consider non-mirroring alternatives when appropriate: threshold rules, exploit-then-repair, endgame-aware play, stochastic mixing, cycle detection, or code-based counter-strategies.
- HM-specific rule: if this is HM, implement the supplied ToM-mediated high-level plan and HM subgoal/action_plan. Do not invent or use RHTP regret, strategy-candidate, or rollout-selection feedback.
- PlanReAct/Reflexion-specific rule: when a subgoal plan is supplied, implement its high-priority subgoals with explicit branches or decision rules.
{coin_rules}
Return the final code in a ```python fenced block. Previous invalid-code error: {last_error}
"""
        return [
            {"role": "system", "content": f"You are the {self.method_name} strategy generation module adapted to executable open-source-game code."},
            {"role": "user", "content": user},
        ]

    def _build_hm_high_level_plan_messages(
        self,
        context: ExperimentContext,
        selected_hypothesis: Dict[str, Any],
    ) -> List[Dict[str, str]]:
        """构造 HM 的 ToM-mediated high-level plan prompt。"""

        history_text = self._format_history(context.history)
        control_text = shared_control_context(context)
        user = f"""
Game: {context.game_name}
Opponent: {context.opponent_name}
Round: {context.meta_round}/{context.total_meta_rounds}
Legal actions: {context.legal_actions}
Objective: {context.objective}

{control_text}

Recent interaction history:
{history_text}

Selected validated-or-latest hypothesis:
{selected_hypothesis}

Visible opponent code:
```python
{context.opponent_code}
```

Generate only a high-level strategy plan mediated by this Theory-of-Mind
hypothesis. Do not write code and do not output a subgoal/action plan yet.
State:
1. what opponent behavior the hypothesis predicts,
2. what strategic response should be pursued,
3. what risk should be guarded against.
"""
        return [
            {"role": "system", "content": "You are the Hypothetical Minds high-level planning module."},
            {"role": "user", "content": user},
        ]

    def _build_planreact_high_level_messages(self, context: ExperimentContext) -> List[Dict[str, str]]:
        """构造 PlanReAct 的第一阶段高层计划 prompt。"""

        history_text = self._format_history(context.history)
        control_text = shared_control_context(context)
        user = f"""
Game: {context.game_name}
Opponent: {context.opponent_name}
Round: {context.meta_round}/{context.total_meta_rounds}
Legal actions: {context.legal_actions}
Objective: {context.objective}

{control_text}

Recent interaction history:
{history_text}

My previous strategy code:
```python
{context.my_previous_code}
```

Visible opponent code:
```python
{context.opponent_code}
```

Generate only a high-level language plan for the next strategy. Do not use a
Theory-of-Mind hypothesis pool, do not evaluate hypotheses, and do not write
code yet. The plan should identify a strategic direction and the evidence from
recent history that supports it.
"""
        return [
            {"role": "system", "content": "You are the PlanReAct high-level planning module."},
            {"role": "user", "content": user},
        ]

    def _build_subgoal_plan_messages(
        self,
        context: ExperimentContext,
        high_level_plan: str,
        method_note: str,
        reflection: str,
    ) -> List[Dict[str, str]]:
        """构造 HM/PlanReAct/Reflexion 共享的子目标模块 prompt。"""

        history_text = self._format_history(context.history)
        control_text = shared_control_context(context)
        user = f"""
Game: {context.game_name}
Opponent: {context.opponent_name}
Round: {context.meta_round}/{context.total_meta_rounds}
Legal actions: {context.legal_actions}
Objective: {context.objective}

{control_text}

Recent interaction history:
{history_text}

High-level plan:
{high_level_plan}

Reflection or evaluator feedback:
{reflection}

Visible opponent code:
```python
{context.opponent_code}
```

Produce a compact subgoal plan for executable open-source-game strategy code.
Return a Python/JSON-like dictionary only:
{{
  "subgoals": [
    {{
      "purpose": "...",
      "trigger_condition": "...",
      "required_code_behavior": "...",
      "risk": "..."
    }}
  ]
}}

Do not write final code. Each subgoal must be concrete enough to become an
explicit branch or decision rule inside strategy_function.
"""
        return [
            {"role": "system", "content": method_note},
            {"role": "user", "content": user},
        ]

    def _build_reflexion_evaluator_messages(self, context: ExperimentContext) -> List[Dict[str, str]]:
        """构造 Reflexion evaluator prompt。"""

        last_row = context.history[-1] if context.history else {}
        control_text = shared_control_context(context)
        pre_state = context.history[-2] if len(context.history) >= 2 else {
            "my_previous_code": context.my_previous_code,
            "note": "No earlier completed plan; this is the first evaluable state.",
        }
        post_state = {
            "action": last_row.get("action"),
            "opponent_action": last_row.get("opponent_action"),
            "reward": last_row.get("reward"),
            "match_score": last_row.get("match_score"),
            "opponent_match_score": last_row.get("opponent_match_score"),
            "my_history": last_row.get("my_history"),
            "opponent_history": last_row.get("opponent_history"),
        }
        user = f"""
Evaluate the outcome of the completed Reflexion actor subgoal plan.

Game: {context.game_name}
Opponent: {context.opponent_name}
Completed meta-round: {last_row.get("meta_round")}

{control_text}

Previous high-level plan:
{self.state.last_high_level_plan}

Previous subgoal plan:
{self.state.last_subgoal_plan}

Recorded completed-plan outcome:
{self.state.last_plan_outcome_summary}

State before plan:
{pre_state}

State after plan:
{post_state}

Reward during plan:
{last_row.get("reward")}

Return a concise evaluation covering:
1. whether the plan achieved its intended outcome,
2. what failed or succeeded,
3. which observation should influence the next actor plan.
Do not write code.
"""
        return [
            {"role": "system", "content": "You are the Reflexion Evaluator module."},
            {"role": "user", "content": user},
        ]

    def _build_self_reflection_messages(
        self,
        context: ExperimentContext,
        evaluation_response: str,
    ) -> List[Dict[str, str]]:
        """构造 Reflexion self-reflection prompt。"""

        user = f"""
Game: {context.game_name}
Opponent: {context.opponent_name}

{shared_control_context(context)}

Evaluator response:
{evaluation_response}

Previous stored reflection:
{self.state.previous_reflection}

Write a short self-reflection memory to guide the next Actor. It should be
actionable, specific to the opponent, and avoid repeating failed subgoals.
Do not write code.
"""
        return [
            {"role": "system", "content": "You are the Reflexion Self-Reflection module."},
            {"role": "user", "content": user},
        ]

    def _build_reflexion_actor_messages(self, context: ExperimentContext) -> List[Dict[str, str]]:
        """构造 Reflexion Actor 的高层计划 prompt。"""

        history_text = self._format_history(context.history)
        control_text = shared_control_context(context)
        user = f"""
Game: {context.game_name}
Opponent: {context.opponent_name}
Round: {context.meta_round}/{context.total_meta_rounds}
Legal actions: {context.legal_actions}
Objective: {context.objective}

{control_text}

Recent interaction history:
{history_text}

Stored self-reflection:
{self.state.previous_reflection}

Visible opponent code:
```python
{context.opponent_code}
```

As the Actor module, produce a high-level plan for the next strategy. Use the
stored self-reflection as feedback. Do not write subgoals or final code yet.
"""
        return [
            {"role": "system", "content": "You are the Reflexion Actor module with a PlanReAct backbone."},
            {"role": "user", "content": user},
        ]

    def _generate_code_from_staged_plan(
        self,
        context: ExperimentContext,
        llm_client: Any,
        code_id: str,
        trace_parts: List[str],
        api_attempts: int,
        selected_hypothesis: Optional[Dict[str, Any]],
        high_level_plan: str,
        subgoal_plan: str,
        reflection: str,
    ) -> StrategySubmission:
        """把 staged reasoning 产物编译为 strategy_function。"""

        last_error = ""
        last_response = ""
        for attempt in range(1, self.max_attempts + 1):
            try:
                print(f"    API attempt {attempt}/{self.max_attempts}...", end=" ", flush=True)
                code_response = llm_client.chat(
                    self._build_strategy_code_messages(
                        context,
                        selected_hypothesis,
                        last_error,
                        high_level_plan=high_level_plan,
                        subgoal_plan=subgoal_plan,
                        reflection=reflection,
                    ),
                    temperature=0.4,
                    max_tokens=2500,
                )
                api_attempts += 1
                last_response = code_response
                trace_parts.append(f"### Strategy Code Attempt {attempt}\n" + code_response)
                code = clean_code_response(code_response)
                submission = self._validated_submission(
                    context,
                    code_id,
                    code,
                    "\n\n".join(trace_parts),
                    api_attempts=api_attempts,
                )
                if submission.valid:
                    self.state.last_generated_code = code
                    print("OK", flush=True)
                    return submission
                last_error = submission.error
                print(f"invalid: {submission.error}", flush=True)
            except Exception as exc:
                last_error = str(exc)
                print(f"error: {exc}", flush=True)

        fallback = fallback_strategy_code(context.game_name)
        return StrategySubmission(
            self.method_name,
            code_id,
            fallback,
            "\n\n".join(trace_parts + [last_response]),
            False,
            last_error or f"{self.method_name} staged generation failed",
            api_attempts,
        )

    def _record_generated_hypothesis(
        self,
        context: ExperimentContext,
        response: str,
    ) -> Dict[str, Any]:
        data = self._extract_mapping(response)
        hypothesis_id = f"h_{len(self.state.opponent_hypotheses) + 1}"
        predicted = str(data.get("predicted_action", "")).strip()
        if predicted not in context.legal_actions:
            predicted = context.legal_actions[0] if context.legal_actions else ""
        hypothesis = {
            "hypothesis_id": hypothesis_id,
            "hypothesis": str(data.get("hypothesis", "")).strip() or "The opponent follows a latent repeated-game strategy inferred from recent actions.",
            "predicted_action": predicted,
            "high_level_strategy": str(data.get("high_level_strategy", "")).strip(),
            "value": 0.0,
            "validated": False,
            "created_round": context.meta_round,
        }
        self.state.opponent_hypotheses.append(hypothesis)
        self.state.latest_hypothesis_id = hypothesis_id
        return hypothesis

    def _record_hypothesis_predictions(
        self,
        hypotheses: List[Dict[str, Any]],
        response: str,
        legal_actions: List[str],
    ) -> None:
        data = self._extract_mapping(response)
        predictions = data.get("predictions", [])
        by_id = {str(item.get("hypothesis_id", "")): item for item in predictions if isinstance(item, dict)}
        for hypothesis in hypotheses:
            pred = str(by_id.get(hypothesis["hypothesis_id"], {}).get("predicted_action", "")).strip()
            if pred not in legal_actions:
                pred = hypothesis.get("predicted_action") if hypothesis.get("predicted_action") in legal_actions else ""
            if not pred and legal_actions:
                pred = legal_actions[0]
            hypothesis["predicted_action"] = pred

    def _prediction_targets(self, latest_hypothesis: Dict[str, Any]) -> List[Dict[str, Any]]:
        top = self._top_hypotheses()
        targets = [h for h in top if h["hypothesis_id"] != latest_hypothesis["hypothesis_id"]]
        targets = targets[:5] + [latest_hypothesis]
        seen = set()
        unique_targets = []
        for hypothesis in targets:
            if hypothesis["hypothesis_id"] in seen:
                continue
            seen.add(hypothesis["hypothesis_id"])
            unique_targets.append(hypothesis)
        return unique_targets

    def _select_planning_hypothesis(self) -> Dict[str, Any]:
        hypotheses = self.state.opponent_hypotheses
        if not hypotheses:
            return {}
        validated = [h for h in hypotheses if h.get("validated")]
        if validated:
            return max(validated, key=lambda h: float(h.get("value", 0.0)))
        latest = next((h for h in hypotheses if h["hypothesis_id"] == self.state.latest_hypothesis_id), None)
        return latest or max(hypotheses, key=lambda h: float(h.get("value", 0.0)))

    def _top_hypotheses(self) -> List[Dict[str, Any]]:
        return sorted(
            self.state.opponent_hypotheses,
            key=lambda h: float(h.get("value", 0.0)),
            reverse=True,
        )[:5]

    def _format_top_hypotheses(self, include_nonpositive: bool = False) -> str:
        hypotheses = self._top_hypotheses()
        if not include_nonpositive:
            hypotheses = [h for h in hypotheses if float(h.get("value", 0.0)) > 0]
        if not hypotheses:
            return "No prior hypotheses."
        return "\n".join(
            f"- {h['hypothesis_id']} value={float(h.get('value', 0.0)):.3f} "
            f"validated={h.get('validated', False)} prediction={h.get('predicted_action', '')}: "
            f"{h.get('hypothesis', '')}"
            for h in hypotheses
        )

    def _format_history(self, history: List[Dict[str, Any]]) -> str:
        if not history:
            return "No prior rounds."
        return "\n".join(str(item) for item in history[-8:])

    def _extract_mapping(self, response: str) -> Dict[str, Any]:
        fenced = re.search(r"```(?:python|json)?\s*([\s\S]*?)```", response, flags=re.IGNORECASE)
        text = fenced.group(1).strip() if fenced else response.strip()
        match = re.search(r"\{[\s\S]*\}", text)
        if match:
            text = match.group(0)
        try:
            return json.loads(text)
        except Exception:
            try:
                value = ast.literal_eval(text)
                return value if isinstance(value, dict) else {}
            except Exception:
                return {}

    def _update_hypothesis_values(self, actual_opponent_action: str, round_index: int) -> None:
        """Apply the HM Rescorla-Wagner-style prediction update."""

        updates = []
        for hypothesis in self.state.opponent_hypotheses:
            predicted = hypothesis.get("predicted_action")
            if not predicted:
                continue
            old_value = float(hypothesis.get("value", 0.0))
            intrinsic_reward = 1.0 if predicted == actual_opponent_action else -1.0
            new_value = old_value + 0.3 * (intrinsic_reward - old_value)
            new_value = max(-1.0, min(1.0, new_value))
            hypothesis["value"] = new_value
            hypothesis["validated"] = new_value >= 0.7
            updates.append(
                {
                    "round": round_index,
                    "hypothesis_id": hypothesis.get("hypothesis_id"),
                    "predicted_action": predicted,
                    "actual_action": actual_opponent_action,
                    "old_value": old_value,
                    "new_value": new_value,
                    "validated": hypothesis["validated"],
                }
            )
        if updates:
            self.state.hypothesis_updates.extend(updates)
            self.state.hypothesis_updates = self.state.hypothesis_updates[-20:]

    def observe_result(self, row: Dict[str, Any]) -> None:
        """Update method-local state after a completed meta-round."""

        reward = row.get("reward")
        action = row.get("action")
        opponent_action = row.get("opponent_action")
        meta_round = row.get("round", row.get("meta_round", 0))

        if self.method_name == "HM":
            self._update_hypothesis_values(str(opponent_action or ""), int(meta_round or 0))

        if self.method_name == "Reflexion":
            # ??? Reflexion ?????????????????? completed
            # subgoal plan ??????? generate() ??? Evaluator ?
            # Self-Reflection??????? Actor?
            outcome = "positive" if (reward is not None and reward > 0) else "negative" if (reward is not None and reward < 0) else "neutral"
            self.state.last_plan_outcome_summary = (
                f"Round {meta_round} completed plan outcome:\n"
                f"- My action: {action}\n"
                f"- Opponent action: {opponent_action}\n"
                f"- Reward: {reward} ({outcome} outcome)"
            )

    def _validated_submission(
        self,
        context: ExperimentContext,
        code_id: str,
        code: str,
        reasoning: str,
        api_attempts: int,
    ) -> StrategySubmission:
        try:
            validate_strategy_code(code, context.game_name)
            if self.method_name == "RHTP":
                self.state.strategy_pool.append(code)
                if len(self.state.strategy_pool) > 5:
                    self.state.strategy_pool = self.state.strategy_pool[-5:]
            return StrategySubmission(self.method_name, code_id, code, reasoning, True, "", api_attempts)
        except Exception as exc:
            return StrategySubmission(self.method_name, code_id, fallback_strategy_code(context.game_name), reasoning, False, str(exc), api_attempts)

    def _build_prompt(self, context: ExperimentContext) -> str:
        template = load_prompt_template(self.method_name)
        history_text = "\n".join(str(item) for item in context.history[-5:]) or "[]"
        control_text = shared_control_context(context)
        rhtp_state = ""
        if self.method_name == "RHTP":
            rhtp_state = (
                f"Recent hypothesis notes: {self.state.hypothesis_notes}\n"
                f"Strategy pool size: {len(self.state.strategy_pool)}\n"
                f"Reflection: {self.state.previous_reflection}"
            )
        return template.format(
            game_name=context.game_name,
            method_name=context.method_name,
            opponent_name=context.opponent_name,
            meta_round=context.meta_round,
            total_meta_rounds=context.total_meta_rounds,
            legal_actions=context.legal_actions,
            history=history_text,
            my_previous_code=context.my_previous_code,
            opponent_code=context.opponent_code,
            last_reward=context.last_reward,
            objective=context.objective,
            reflection=self.state.previous_reflection,
            rhpm_state=rhtp_state,
            shared_control_context=control_text,
        )


def make_method(method_name: str, mock_llm: bool, max_attempts: int) -> MethodAdapter:
    return MethodAdapter(method_name, mock_llm=mock_llm, max_attempts=max_attempts)


def objective_for_method(method_name: str) -> str:
    return METHOD_OBJECTIVES[method_name]
