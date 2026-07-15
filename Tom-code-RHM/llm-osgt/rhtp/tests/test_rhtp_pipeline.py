"""RHTP 模块集成与实验配置测试。"""

from __future__ import annotations

import unittest

from rhtp.experiment2.config import ALL_METHODS
from rhtp.experiment2.code_utils import validate_strategy_code as validate_experiment_strategy_code
from rhtp.experiment2.llm_opponents import (
    generate_opponent_placeholder_code,
    is_llm_opponent,
    load_opponent_prompt,
)
from rhtp.experiment2.methods import ExperimentContext, make_method
from rhtp.experiment2.opponents import OPPONENTS_BY_GAME
from rhtp.runner import run_mock_ipd_episode
from rhtp.schemas import MemoryState, ObservationState, StrategicGoal
from rhtp.strategy_generation import (
    generate_fallback_strategy_code,
    generate_strategy_code,
    inspect_ipd_strategy_behavior,
    summarize_ipd_decision_context,
    validate_strategy_code_standard,
)


class RHTPPipelineTests(unittest.TestCase):
    """验证各模块产物能通过 runner 形成完整闭环。"""

    def test_mock_episode_records_every_rhtp_artifact(self) -> None:
        states = run_mock_ipd_episode(rounds=2)

        self.assertEqual(len(states), 2)
        final = states[-1]
        self.assertIsNotNone(final.selected_hypothesis)
        self.assertIsNotNone(final.strategic_goal)
        self.assertIsNotNone(final.reflection)
        self.assertEqual(len(final.strategy_candidates), 6)
        self.assertIsNotNone(final.strategy_selection)
        self.assertTrue(final.strategy_selection.selected_candidate_id)
        self.assertEqual(final.generated_code.validation_status, "valid")
        self.assertIn("selection_score", final.generated_code.metadata)
        self.assertEqual(len(final.memory.observations), 2)
        self.assertEqual(len(final.memory.selected_goal_history), 2)
        self.assertEqual(len(final.memory.strategy_pool_history), 2)
        self.assertEqual(len(final.memory.strategy_selection_history), 2)
        self.assertEqual(len(final.memory.code_history), 2)

    def test_all_game_fallbacks_satisfy_code_contract(self) -> None:
        actions = {
            "IPD": ["C", "D"],
            "IRPS": ["R", "P", "S"],
            "IBS": ["A", "B"],
            "COIN": ["UP", "DOWN", "LEFT", "RIGHT"],
        }
        for game_name, legal_actions in actions.items():
            with self.subTest(game_name=game_name):
                validate_strategy_code_standard(
                    generate_fallback_strategy_code(game_name),
                    game_name,
                    legal_actions,
                )

    def test_validator_rejects_imports(self) -> None:
        code = (
            "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n"
            "    import os\n"
            "    return 'C'\n"
        )
        with self.assertRaisesRegex(ValueError, "import"):
            validate_strategy_code_standard(code, "IPD", ["C", "D"])

    def test_experiment_validator_rejects_cross_program_global_state(self) -> None:
        code = (
            "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n"
            "    global _deviation\n"
            "    if not my_history:\n"
            "        _deviation = False\n"
            "    return 'P' if not _deviation else 'R'\n"
        )
        with self.assertRaisesRegex(ValueError, "global/nonlocal"):
            validate_experiment_strategy_code(code, "IRPS")

    def test_experiment_validator_checks_nonempty_history_branches(self) -> None:
        code = (
            "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n"
            "    if not opp_history:\n"
            "        return 'R'\n"
            "    return _rng_next()\n"
        )
        with self.assertRaisesRegex(ValueError, "history length 1"):
            validate_experiment_strategy_code(code, "IRPS")

    def test_coin_validator_rejects_state_get_and_helper_redefinition(self) -> None:
        state_get_code = (
            "def strategy_function(state, my_history, opp_history, my_program_code, opponent_program_code):\n"
            "    value = state.get('A')\n"
            "    return 'UP'\n"
        )
        with self.assertRaisesRegex(ValueError, "state.get"):
            validate_experiment_strategy_code(state_get_code, "COIN")

        helper_redefinition_code = (
            "def find_my_position(state, player_id):\n"
            "    return None\n"
            "def strategy_function(state, my_history, opp_history, my_program_code, opponent_program_code):\n"
            "    return 'UP'\n"
        )
        with self.assertRaisesRegex(ValueError, "only one top-level function"):
            validate_experiment_strategy_code(helper_redefinition_code, "COIN")

        runtime_type_error_code = (
            "def strategy_function(state, my_history, opp_history, my_program_code, opponent_program_code):\n"
            "    my_coin, opp_coin = find_coin_positions(state, 'A')\n"
            "    target = my_coin[0]\n"
            "    value = target[0]\n"
            "    return 'UP'\n"
        )
        with self.assertRaisesRegex(ValueError, "dry-run"):
            validate_experiment_strategy_code(runtime_type_error_code, "COIN")

    def test_coin_validators_reject_numpy_style_scalar_coordinate_comparison(self) -> None:
        code = (
            "def strategy_function(state, my_history, opp_history, my_program_code, opponent_program_code):\n"
            "    my_coin, opp_coin = find_coin_positions(state, 'A')\n"
            "    predicted_target = my_coin\n"
            "    if opp_history and predicted_target is not None:\n"
            "        if any((coin == predicted_target).all() for coin in (my_coin, opp_coin) if coin is not None):\n"
            "            return 'UP'\n"
            "    return 'DOWN'\n"
        )
        with self.assertRaisesRegex(ValueError, "all"):
            validate_experiment_strategy_code(code, "COIN")
        with self.assertRaisesRegex(ValueError, "all"):
            validate_strategy_code_standard(code, "COIN", ["UP", "DOWN", "LEFT", "RIGHT"])

    def test_rhtp_strategy_generation_uses_clean_fallback_after_invalid_llm_outputs(self) -> None:
        class InvalidCoinLLM:
            def chat(self, prompt, temperature=0.0, max_tokens=0):
                return (
                    "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n"
                    "    import os\n"
                    "    return 'UP'\n"
                )

        observation = ObservationState(
            game_name="COIN",
            round_index=1,
            legal_actions=["UP", "DOWN", "LEFT", "RIGHT"],
            textual_summary="COIN test observation.",
        )
        goal = StrategicGoal(
            goal_id="g1",
            source_hypothesis_id="h1",
            goal_text="Collect own coin safely.",
        )
        artifact = generate_strategy_code(
            observation,
            MemoryState(),
            selected_hypothesis=None,
            strategic_goal=goal,
            reflection=None,
            llm_client=InvalidCoinLLM(),
            mock_llm=False,
            max_attempts=2,
        )

        self.assertEqual(artifact.validation_status, "valid")
        self.assertIn("candidate_source", artifact.metadata)
        validate_strategy_code_standard(artifact.code_text, "COIN", observation.legal_actions)

    def test_rhtp_strategy_generation_uses_game_specific_prompt(self) -> None:
        class CapturingIRPSLLM:
            def __init__(self):
                self.prompt = ""

            def chat(self, prompt, temperature=0.0, max_tokens=0):
                self.prompt = str(prompt)
                return (
                    "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n"
                    "    return 'P'\n"
                )

        observation = ObservationState(
            game_name="IRPS",
            round_index=1,
            legal_actions=["R", "P", "S"],
            textual_summary="IRPS prompt routing test.",
        )
        goal = StrategicGoal(
            goal_id="g1",
            source_hypothesis_id="h1",
            goal_text="Exploit predictable rock play.",
        )
        llm = CapturingIRPSLLM()

        artifact = generate_strategy_code(
            observation,
            MemoryState(),
            selected_hypothesis=None,
            strategic_goal=goal,
            reflection=None,
            llm_client=llm,
            mock_llm=False,
            max_attempts=1,
        )

        self.assertEqual(artifact.validation_status, "valid")
        self.assertIn("Iterated Rock-Paper-Scissors", llm.prompt)
        self.assertNotIn("Prisoner's Dilemma", llm.prompt)

    def test_ipd_behavior_probe_records_choices_without_rejecting(self) -> None:
        code = (
            "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n"
            "    if opp_history and all(action == 'D' for action in opp_history):\n"
            "        return 'C'\n"
            "    return 'C'\n"
        )
        observation = ObservationState(
            game_name="IPD",
            round_index=2,
            legal_actions=["C", "D"],
            textual_summary="IPD test observation.",
            opponent_history=["D", "D"],
        )

        validate_strategy_code_standard(code, "IPD", ["C", "D"])
        probe = inspect_ipd_strategy_behavior(code, observation)

        self.assertTrue(probe["prior_opponent_all_defect"])
        self.assertEqual(probe["after_repeated_defection"], "C")

    def test_ipd_decision_context_is_evidence_not_policy(self) -> None:
        observation = ObservationState(
            game_name="IPD",
            round_index=2,
            legal_actions=["C", "D"],
            my_history=["C", "D"],
            opponent_history=["D", "D"],
        )
        memory = MemoryState()

        context = summarize_ipd_decision_context(observation, memory)

        self.assertIn("Decision support only", context)
        self.assertIn("does not force C or D", context)

    def test_rhtp_strategy_generation_records_ipd_probe_without_policy_rejection(self) -> None:
        class BadIPDLLM:
            def chat(self, prompt, temperature=0.0, max_tokens=0):
                return (
                    "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n"
                    "    if opp_history and all(action == 'D' for action in opp_history):\n"
                    "        return 'C'\n"
                    "    return 'C'\n"
                )

        observation = ObservationState(
            game_name="IPD",
            round_index=2,
            legal_actions=["C", "D"],
            textual_summary="IPD all-D opponent has been observed.",
            opponent_history=["D", "D", "D"],
        )
        memory = MemoryState(metadata={
            "best_code_text": (
                "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n"
                "    if opp_history and all(action == 'D' for action in opp_history):\n"
                "        return 'C'\n"
                "    return 'C'\n"
            )
        })
        goal = StrategicGoal(
            goal_id="g1",
            source_hypothesis_id="h1",
            goal_text="Defend against persistent defection.",
        )
        artifact = generate_strategy_code(
            observation,
            memory,
            selected_hypothesis=None,
            strategic_goal=goal,
            reflection=None,
            llm_client=BadIPDLLM(),
            mock_llm=False,
            max_attempts=1,
        )

        self.assertEqual(artifact.validation_status, "valid")
        self.assertEqual(
            artifact.metadata["behavior_probe"]["after_repeated_defection"],
            "C",
        )


class ExperimentComparisonContractTests(unittest.TestCase):
    def test_only_requested_methods_are_public(self) -> None:
        self.assertEqual(
            ALL_METHODS,
            ["RHTP", "HM", "Reflexion", "PlanReAct", "LLM"],
        )

    def test_opponent_registry_uses_discriminative_fixed_opponents(self) -> None:
        expected_names = {
            "IPD": {
                "Tit for Tat", "Always Defect", "Deceptive Phase-Switch LLM",
                "Corrective Punisher LLM", "Code-Aware Exploiter LLM",
            },
            "IRPS": {
                "Rock Cycle", "Beat Last", "Phase-Switch Cycle",
                "Code-Aware Counter LLM",
            },
            "IBS": {
                "Always A", "Tit-for-Coordination", "Stubborn B",
                "Alternating Convention Switcher",
            },
            "COIN": {
                "Own-Coin Greedy", "COIN Code-Aware Exploiter LLM",
                "Defensive Interceptor LLM",
            },
        }
        expected_counts = {"IPD": 5, "IRPS": 4, "IBS": 4, "COIN": 3}
        expected_fixed_counts = {"IPD": 2, "IRPS": 2, "IBS": 2, "COIN": 1}
        required_context = {
            "{round_num}", "{my_last_action}", "{my_last_reward}",
            "{opponent_last_action}", "{opponent_last_reward}",
            "{my_action_history}", "{opponent_action_history}",
            "{history_summary}", "{my_previous_code}", "{opponent_previous_code}",
        }

        for game_name, opponents in OPPONENTS_BY_GAME.items():
            with self.subTest(game_name=game_name):
                fixed = [opponent for opponent in opponents if not is_llm_opponent(opponent.name)]
                llm_driven = [opponent for opponent in opponents if is_llm_opponent(opponent.name)]

                self.assertEqual({opponent.name for opponent in opponents}, expected_names[game_name])
                self.assertEqual(len(opponents), expected_counts[game_name])
                self.assertEqual(len(fixed), expected_fixed_counts[game_name])
                self.assertEqual(len(llm_driven), expected_counts[game_name] - expected_fixed_counts[game_name])
                self.assertTrue(all(opponent.code_text.strip() for opponent in fixed))
                self.assertTrue(all(not opponent.code_text.strip() for opponent in llm_driven))
                if game_name == "IPD":
                    always_defect = next(opponent for opponent in fixed if opponent.name == "Always Defect")
                    self.assertIn("return 'D'", always_defect.code_text)

                fallback_codes = []
                for opponent in llm_driven:
                    fallback = generate_opponent_placeholder_code(game_name, opponent.name)
                    validate_experiment_strategy_code(fallback, game_name)
                    fallback_codes.append(fallback)
                    prompt = load_opponent_prompt(opponent.name)
                    self.assertTrue(
                        required_context.issubset(set(token for token in required_context if token in prompt)),
                        f"{opponent.name} 缺少完整跨轮上下文",
                    )
                self.assertEqual(len(set(fallback_codes)), len(llm_driven))

    def _context(self, method_name: str, history=None) -> ExperimentContext:
        return ExperimentContext(
            game_name="IPD",
            method_name=method_name,
            opponent_name="Tit for Tat",
            seed=1,
            meta_round=1 if not history else 2,
            total_meta_rounds=2,
            legal_actions=["C", "D"],
            history=history or [],
            my_previous_code="def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n    return 'C'\n",
            opponent_code="def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n    return 'C'\n",
            last_reward=3.0,
            objective="Maximize score.",
        )

    def test_planreact_uses_high_level_plan_subgoal_and_code_stages(self) -> None:
        class FakeLLM:
            def __init__(self):
                self.calls = []

            def chat(self, prompt, temperature=0.0, max_tokens=0):
                self.calls.append(prompt)
                if len(self.calls) == 1:
                    return "High-level plan: cooperate first, punish repeated defection."
                if len(self.calls) == 2:
                    return "{'subgoals': [{'purpose': 'probe reciprocity', 'trigger_condition': 'first round', 'required_code_behavior': 'return C', 'risk': 'exploitation'}]}"
                return "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n    return 'C'\n"

        llm = FakeLLM()
        method = make_method("PlanReAct", mock_llm=False, max_attempts=1)
        submission = method.generate(self._context("PlanReAct"), llm_client=llm)

        self.assertTrue(submission.valid)
        self.assertEqual(len(llm.calls), 3)
        self.assertIn("PlanReAct High-Level Plan", submission.reasoning_trace)
        self.assertIn("PlanReAct Subgoal Plan", submission.reasoning_trace)

    def test_hm_uses_tom_high_level_plan_without_rhtp_private_selection_feedback(self) -> None:
        class FakeLLM:
            def __init__(self):
                self.calls = []

            def chat(self, prompt, temperature=0.0, max_tokens=0):
                self.calls.append(prompt)
                idx = len(self.calls)
                if idx == 1:
                    return "{'hypothesis': 'opponent reciprocates cooperation', 'predicted_action': 'C', 'high_level_strategy': 'cooperate unless exploited'}"
                if idx == 2:
                    return "{'predictions': [{'hypothesis_id': 'h_1', 'predicted_action': 'C'}]}"
                if idx == 3:
                    return "High-level strategy: preserve mutual cooperation and punish repeated defection."
                if idx == 4:
                    return "{'subgoals': [{'purpose': 'preserve cooperation', 'trigger_condition': 'opponent cooperates', 'required_code_behavior': 'return C', 'risk': 'exploitation'}], 'action_plan': ['cooperate first', 'punish repeated defection']}"
                if idx == 5:
                    return "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n    if opp_history and opp_history[-1] == 'D':\n        return 'D'\n    return 'C'\n"
                raise AssertionError(f"Unexpected call {idx}")

        llm = FakeLLM()
        method = make_method("HM", mock_llm=False, max_attempts=1)
        submission = method.generate(self._context("HM"), llm_client=llm)

        self.assertTrue(submission.valid)
        self.assertEqual(len(llm.calls), 5)
        self.assertIn("HM High-Level Plan", submission.reasoning_trace)
        self.assertIn("HM Subgoal Action Plan", submission.reasoning_trace)
        self.assertTrue(any("subgoal/action planner" in str(call).lower() for call in llm.calls))
        joined_calls = "\n".join(str(call).lower() for call in llm.calls)
        self.assertNotIn("plan" + "task", joined_calls)
        self.assertNotIn("task-adherence", joined_calls)
        self.assertIn("rollout-selection feedback", joined_calls)

    def test_reflexion_evaluates_completed_plan_before_next_actor(self) -> None:
        class FakeLLM:
            def __init__(self):
                self.calls = []

            def chat(self, prompt, temperature=0.0, max_tokens=0):
                self.calls.append(str(prompt))
                idx = len(self.calls)
                if idx in {1, 6}:
                    return "High-level plan: adapt using stored feedback."
                if idx in {2, 7}:
                    return "{'subgoals': [{'purpose': 'avoid exploitation', 'trigger_condition': 'opponent defects', 'required_code_behavior': 'return D', 'risk': 'mutual defection'}]}"
                if idx in {3, 8}:
                    return "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n    return 'C'\n"
                if idx == 4:
                    return "Evaluator: the previous plan earned positive reward and should keep cooperation guarded."
                if idx == 5:
                    return "Reflection: keep guarded cooperation but punish repeated defection."
                raise AssertionError(f"Unexpected call {idx}")

        llm = FakeLLM()
        method = make_method("Reflexion", mock_llm=False, max_attempts=1)
        first = method.generate(self._context("Reflexion"), llm_client=llm)
        self.assertTrue(first.valid)

        row = {
            "game": "IPD",
            "method": "Reflexion",
            "opponent": "Tit for Tat",
            "meta_round": 1,
            "action": "C",
            "reward": 3.0,
            "opponent_action": "C",
            "my_history": ["C", "C"],
            "opponent_history": ["C", "C"],
        }
        method.observe_result(row)
        second = method.generate(self._context("Reflexion", history=[row]), llm_client=llm)

        self.assertTrue(second.valid)
        self.assertEqual(len(llm.calls), 8)
        self.assertIn("Reflexion Evaluator", second.reasoning_trace)
        self.assertIn("Reflexion Self-Reflection", second.reasoning_trace)


if __name__ == "__main__":
    unittest.main()
