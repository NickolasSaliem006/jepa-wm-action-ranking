import json
import unittest

import numpy as np

from src.adapters.smoke import ToyReach
from src.evaluation.runner import Transition, run_episode
from src.planners import PlannerConfig


class RecordingEnv:
    action_low = np.array([-2.0, 0.0])
    action_high = np.array([-1.0, 1.0])

    def __init__(self, stop=None, at=2):
        self.stop = stop
        self.at = at
        self.actions = []

    def reset(self, seed):
        self.seed = seed
        return 0, "fixed goal"

    def step(self, action):
        self.actions.append(action.copy())
        count = len(self.actions)
        signal = self.stop if count == self.at else None
        return Transition(count, signal == "success", signal == "terminated", signal == "truncated", 1.0)


def evaluate(env, *, method="jepa", scorer=None, max_env_steps=11):
    config = PlannerConfig(method=method, candidates=4, horizon=3, chunk_size=2)
    return run_episode(
        env,
        config,
        scorer=scorer,
        seed=12,
        max_env_steps=max_env_steps,
        actions_per_model_step=2,
        task="test",
        checkpoint_id="test-scorer",
        commit="test-revision",
    )


class RunnerTests(unittest.TestCase):
    def test_replan_uses_latest_observation_and_preserves_packed_actions(self):
        env = RecordingEnv()
        observations, selected_chunks = [], []

        def score(observation, goal, candidates):
            self.assertEqual(goal, "fixed goal")
            self.assertEqual(candidates.shape, (4, 3, 4))
            observations.append(observation)
            selected_chunks.append(candidates[-1, :2].reshape(4, 2).copy())
            return np.arange(4)[::-1]

        row = evaluate(env, scorer=score)
        self.assertEqual(observations, [0, 4, 8])
        self.assertEqual(env.seed, row["seed"])
        np.testing.assert_array_equal(env.actions, np.concatenate(selected_chunks)[:11])
        self.assertTrue(np.all(np.asarray(env.actions) >= env.action_low))
        self.assertTrue(np.all(np.asarray(env.actions) <= env.action_high))
        self.assertEqual(row["env_steps"], 11)
        self.assertEqual(row["stop_reason"], "step_limit")
        self.assertEqual(row["config"]["execution"]["actions_per_model_step"], 2)
        self.assertEqual([d["selected_predicted_cost"] for d in row["decisions"]], [0.0] * 3)
        self.assertEqual([d["sequences_scored"] for d in row["decisions"]], [4] * 3)
        self.assertIsNone(row["peak_gpu_memory_bytes"])
        self.assertGreaterEqual(row["planning_latency_p95_ms"], row["planning_latency_median_ms"])
        json.dumps(row, allow_nan=False)

    def test_cem_logs_the_full_budget_even_when_execution_stops_early(self):
        def score(obs, goal, batch):
            return (batch ** 2).sum(axis=(1, 2))

        row = evaluate(RecordingEnv(), method="cem", scorer=score, max_env_steps=1)
        decision, = row["decisions"]
        self.assertEqual(decision["sequences_scored"], 12)
        self.assertEqual(len(decision["best_cost_by_round"]), 3)
        self.assertEqual(decision["selected_predicted_cost"], min(decision["best_cost_by_round"]))

    def test_stop_during_first_model_step(self):
        for signal in ("success", "terminated", "truncated"):
            with self.subTest(signal=signal):
                row = evaluate(RecordingEnv(signal, at=1), method="random")
                self.assertEqual(row["env_steps"], 1)
                self.assertEqual(row["stop_reason"], signal)
                self.assertEqual(row["success"], signal == "success")
                self.assertIsNone(row["decisions"][0]["selected_predicted_cost"])

    def test_matched_seed_replays_controls(self):
        first, second = RecordingEnv(), RecordingEnv()
        evaluate(first, method="random")
        evaluate(second, method="random")
        np.testing.assert_array_equal(first.actions, second.actions)
        initial, goal = ToyReach().reset(12)
        repeated_initial, repeated_goal = ToyReach().reset(12)
        np.testing.assert_array_equal(initial, repeated_initial)
        np.testing.assert_array_equal(goal, repeated_goal)

    def test_rejects_zero_step_limit(self):
        with self.assertRaisesRegex(ValueError, "max_env_steps"):
            evaluate(RecordingEnv(), max_env_steps=0)


if __name__ == "__main__":
    unittest.main()
