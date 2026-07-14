"""Experiment 2 reproducibility, isolation, and RHTP memory tests."""

from __future__ import annotations

import random
import unittest

from game.base import run_match_with_seed
from rhtp.experiment2.run_experiment2 import (
    build_condition_seed,
    build_strategy_code_id,
)
from rhtp.memory import update_memory
from rhtp.observation import summarize_observation
from rhtp.schemas import (
    MemoryState,
    ObservationState,
    StrategicGoal,
    StrategyCodeArtifact,
)
from rhtp.strategy_generation import generate_strategy_code


IPD_C_CODE = (
    "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n"
    "    return 'C'\n"
)
IPD_D_CODE = (
    "def strategy_function(my_history, opp_history, my_program_code, opponent_program_code):\n"
    "    return 'D'\n"
)


class ExperimentIsolationTests(unittest.TestCase):
    """Keep parallel experiment conditions reproducible and isolated."""

    def test_condition_seed_is_paired_across_methods(self) -> None:
        seed = build_condition_seed("COIN", "Own-Coin Greedy", 3)
        self.assertEqual(seed, build_condition_seed("COIN", "Own-Coin Greedy", 3))
        self.assertNotEqual(seed, build_condition_seed("COIN", "Own-Coin Greedy", 4))

    def test_strategy_ids_include_full_condition_identity(self) -> None:
        first = build_strategy_code_id(
            role="agent",
            game_name="IRPS",
            method_name="RHTP",
            opponent_name="Rock Cycle",
            seed_index=1,
            round_num=2,
        )
        second = build_strategy_code_id(
            role="agent",
            game_name="IRPS",
            method_name="RHTP",
            opponent_name="Beat Last",
            seed_index=1,
            round_num=2,
        )
        opponent_for_hm = build_strategy_code_id(
            role="opponent",
            game_name="IRPS",
            method_name="HM",
            opponent_name="Rock Cycle",
            seed_index=1,
            round_num=2,
        )

        self.assertNotEqual(first, second)
        self.assertNotEqual(first, opponent_for_hm)
        self.assertIn("rhtp", first)
        self.assertIn("rock_cycle", first)

    def test_seeded_match_restores_global_rng_and_reproduces_result(self) -> None:
        class RandomGame:
            def run_match(self, _agent_a, _agent_b):
                return {"sample": [random.random() for _ in range(4)]}

        random.seed(991)
        expected_next = random.random()
        random.seed(991)
        first = run_match_with_seed(RandomGame(), "a", "b", random_seed=123)
        actual_next = random.random()
        random.seed(456)
        second = run_match_with_seed(RandomGame(), "a", "b", random_seed=123)

        self.assertEqual(first, second)
        self.assertEqual(actual_next, expected_next)


class RHTPMemoryTests(unittest.TestCase):
    """Verify that RHTP keeps reward-grounded strategy memory."""

    def _artifact(self, code_id: str, code_text: str) -> StrategyCodeArtifact:
        return StrategyCodeArtifact(
            code_id=code_id,
            code_text=code_text,
            source_goal_id="g1",
            validation_status="valid",
            metadata={"generator": "test"},
        )

    def test_memory_retains_highest_reward_valid_code(self) -> None:
        memory = MemoryState()
        update_memory(
            memory,
            ObservationState(game_name="IPD", round_index=1, my_reward=3.0),
            generated_code=self._artifact("c1", IPD_C_CODE),
        )
        update_memory(
            memory,
            ObservationState(game_name="IPD", round_index=2, my_reward=1.0),
            generated_code=self._artifact("c2", IPD_D_CODE),
        )

        self.assertEqual(memory.metadata["best_code_id"], "c1")
        self.assertEqual(memory.metadata["best_code_text"], IPD_C_CODE)
        self.assertEqual(memory.metadata["best_code_reward"], 3.0)

    def test_invalid_generation_can_reuse_memory_best_code(self) -> None:
        class InvalidLLM:
            def chat(self, prompt, temperature=0.0, max_tokens=0):
                return "not executable strategy code"

        memory = MemoryState(metadata={
            "best_code_id": "historical_best",
            "best_code_text": IPD_C_CODE,
            "best_code_reward": 3.0,
        })
        observation = ObservationState(
            game_name="IPD",
            round_index=2,
            legal_actions=["C", "D"],
            textual_summary="Complete trajectory test.",
        )
        goal = StrategicGoal(
            goal_id="g1",
            source_hypothesis_id="h1",
            goal_text="Keep the high-reward strategy while remaining adaptive.",
        )

        artifact = generate_strategy_code(
            observation,
            memory,
            selected_hypothesis=None,
            strategic_goal=goal,
            reflection=None,
            llm_client=InvalidLLM(),
            max_attempts=1,
            code_id="rhtp_ipd_tit_for_tat_s1_m2",
        )

        self.assertEqual(artifact.code_id, "rhtp_ipd_tit_for_tat_s1_m2")
        self.assertEqual(artifact.validation_status, "valid")
        self.assertEqual(artifact.metadata["candidate_source"], "memory_best")
        self.assertEqual(artifact.code_text, IPD_C_CODE)

    def test_observation_summary_exposes_trajectory_patterns(self) -> None:
        observation = ObservationState(
            game_name="IRPS",
            round_index=2,
            my_history=["R", "P", "S", "R"],
            opponent_history=["R", "R", "P", "R"],
            legal_actions=["R", "P", "S"],
        )
        summary = summarize_observation(observation)

        self.assertIn("对方动作频率", summary)
        self.assertIn("对方动作转移", summary)


if __name__ == "__main__":
    unittest.main()
