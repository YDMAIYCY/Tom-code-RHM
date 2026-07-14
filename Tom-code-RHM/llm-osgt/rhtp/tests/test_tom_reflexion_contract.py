"""RHTP 对 HM 假设验证与 RHM regret 公式的契约测试。"""

from __future__ import annotations

import unittest

from rhtp.reflexion import build_reflection, compute_average_regret, compute_regret
from rhtp.runner import _generate_latest_hypothesis, _has_good_hypothesis, _predict_evaluation_set
from rhtp.schemas import ObservationState
from rhtp.tom import (
    add_hypothesis,
    create_hypothesis_pool,
    evaluate_hypothesis_prediction,
    select_hypotheses_for_evaluation,
)


class HypotheticalMindsContractTests(unittest.TestCase):
    """锁定 Hypothetical-Minds 的 top-k + latest 与价值更新规则。"""

    def test_evaluation_set_contains_top_k_old_and_latest_once(self) -> None:
        pool = create_hypothesis_pool(top_k=2)
        add_hypothesis(pool, "old-low", "h_1", value=-0.2)
        add_hypothesis(pool, "old-best", "h_2", value=0.9)
        add_hypothesis(pool, "old-second", "h_3", value=0.7)
        add_hypothesis(pool, "latest", "h_4", value=0.0)

        selected = select_hypotheses_for_evaluation(pool)

        self.assertEqual([item.hypothesis_id for item in selected], ["h_2", "h_3", "h_4"])

    def test_value_update_matches_hm_rescorla_wagner_rule(self) -> None:
        pool = create_hypothesis_pool(alpha=0.3, validated_threshold=0.7)
        hypothesis = add_hypothesis(pool, "predicts defection", "h_1", value=0.6)
        hypothesis.predicted_action = "D"

        update = evaluate_hypothesis_prediction(
            hypothesis,
            actual_action="D",
            alpha=pool.alpha,
            correct_guess_reward=pool.correct_guess_reward,
            validated_threshold=pool.validated_threshold,
        )

        self.assertAlmostEqual(update["new_value"], 0.72)
        self.assertTrue(hypothesis.validated)

    def test_generation_stops_after_good_hypothesis_found(self) -> None:
        pool = create_hypothesis_pool(validated_threshold=0.7)
        add_hypothesis(pool, "stable opponent model", "h_1", value=0.71)
        observation = ObservationState(
            game_name="IPD",
            round_index=2,
            opponent_action="C",
            legal_actions=["C", "D"],
        )

        self.assertTrue(_has_good_hypothesis(pool))
        _generate_latest_hypothesis(observation, memory=None, pool=pool, llm_client=None, mock_llm=True)

        self.assertEqual([item.hypothesis_id for item in pool.hypotheses], ["h_1"])

    def test_generation_continues_until_good_hypothesis_found(self) -> None:
        pool = create_hypothesis_pool(validated_threshold=0.7)
        add_hypothesis(pool, "weak opponent model", "h_1", value=0.69)
        observation = ObservationState(
            game_name="IPD",
            round_index=2,
            opponent_action="C",
            legal_actions=["C", "D"],
        )

        self.assertFalse(_has_good_hypothesis(pool))
        _generate_latest_hypothesis(observation, memory=None, pool=pool, llm_client=None, mock_llm=True)

        self.assertEqual(len(pool.hypotheses), 2)

    def test_good_hypothesis_evaluation_uses_top_k_without_latest_noise(self) -> None:
        pool = create_hypothesis_pool(top_k=1, validated_threshold=0.7)
        best = add_hypothesis(pool, "predicts cooperation", "h_1", value=0.9)
        noise = add_hypothesis(pool, "stale noisy latest", "h_2", value=-0.2)
        observation = ObservationState(
            game_name="IPD",
            round_index=3,
            opponent_action="C",
            legal_actions=["C", "D"],
        )

        _predict_evaluation_set(
            observation,
            memory=None,
            pool=pool,
            round_index=3,
            llm_client=None,
            mock_llm=True,
        )

        self.assertIsNotNone(best.predicted_action)
        self.assertIsNone(noise.predicted_action)


class RHMReflexionContractTests(unittest.TestCase):
    """锁定 Experiment 2 环境 payoff 与程序化后悔值计算。"""

    def test_ipd_regret_uses_experiment_environment_payoffs(self) -> None:
        regret, best_action, actual, best = compute_regret("IPD", "C", "D", ["C", "D"])

        self.assertEqual(best_action, "D")
        self.assertEqual(actual, 0.0)
        self.assertEqual(best, 1.0)
        self.assertEqual(regret, 1.0)

    def test_average_regret_is_mean_over_base_rounds(self) -> None:
        average, _, actual, best = compute_average_regret(
            "IPD",
            ["C", "D"],
            ["D", "C"],
            ["C", "D"],
        )

        self.assertEqual(average, 0.5)
        self.assertEqual(actual, 2.5)
        self.assertEqual(best, 3.0)

    def test_mutual_cooperation_has_no_false_hindsight_regret(self) -> None:
        average, best_action, actual, best = compute_average_regret(
            "IPD",
            ["C", "C", "C", "C"],
            ["C", "C", "C", "C"],
            ["C", "D"],
        )

        self.assertEqual(average, 0.0)
        self.assertEqual(best_action, "C")
        self.assertEqual(actual, best)

    def test_retaliation_trajectory_prefers_restoring_cooperation(self) -> None:
        average, best_action, actual, best = compute_average_regret(
            "IPD",
            ["C", "D", "D", "D"],
            ["C", "C", "D", "D"],
            ["C", "D"],
        )

        self.assertGreater(average, 0.0)
        self.assertEqual(best_action, "C")
        self.assertGreater(best, actual)

    def test_coin_reflection_uses_rollout_regret_when_available(self) -> None:
        observation = ObservationState(
            game_name="COIN",
            round_index=1,
            my_action="UP",
            opponent_action="DOWN",
            my_reward=-0.2,
            opponent_reward=0.4,
            my_history=["UP"],
            opponent_history=["DOWN"],
            legal_actions=["UP", "DOWN", "LEFT", "RIGHT"],
            metadata={
                "coin_rollout_regret": {
                    "actual_average_reward": -0.2,
                    "best_candidate": "own_coin_greedy",
                    "best_candidate_average_reward": 0.3,
                    "regret": 0.5,
                }
            },
        )

        reflection = build_reflection(observation)

        self.assertAlmostEqual(reflection.average_regret_value, 0.5)
        self.assertEqual(reflection.best_response_action, "own_coin_greedy")
        self.assertIn("coin_rollout_regret", reflection.metadata)


if __name__ == "__main__":
    unittest.main()
