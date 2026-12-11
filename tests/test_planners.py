import unittest

import numpy as np

from src.planners import Planner, PlannerConfig, terminal_latent_mse


def make_planner(method, *, seed=123, **options):
    settings = {"candidates": 16, "horizon": 3, "chunk_size": 2, **options}
    return Planner(
        PlannerConfig(method, **settings),
        action_low=[-1, 0.1],
        action_high=[1, 0.9],
        rng=np.random.default_rng(seed),
    )


class PlannerTests(unittest.TestCase):
    def test_single_only_draws_one_and_both_baselines_skip_the_scorer(self):
        def unexpected(*args):
            self.fail("baseline called the model")

        single = make_planner("single").plan(None, None, unexpected)
        random = make_planner("random").plan(None, None, unexpected)
        self.assertIsNone(single.costs)
        self.assertIsNone(random.costs)
        self.assertIsNone(random.ranked_indices)
        self.assertEqual(random.best_costs, ())
        self.assertEqual(single.candidates.shape, (1, 3, 2))
        self.assertEqual(random.candidates.shape, (16, 3, 2))
        self.assertEqual(single.selected_index, 0)
        np.testing.assert_array_equal(single.sequence, random.candidates[0])
        np.testing.assert_array_equal(random.actions, random.candidates[random.selected_index, :2])

    def test_random_uses_a_reproducible_index_without_shifting_jepa_proposals(self):
        random, replay, jepa = (make_planner(method) for method in ("random", "random", "jepa"))
        indices = []
        for _ in range(8):
            result = random.plan(None, None)
            other = replay.plan(None, None)
            ranked = jepa.plan(None, None, lambda obs, goal, batch: np.zeros(len(batch)))
            np.testing.assert_array_equal(result.candidates, ranked.candidates)
            np.testing.assert_array_equal(result.actions, other.actions)
            self.assertEqual(ranked.selected_index, 0)  # Stable ties.
            indices.append(result.selected_index)
        self.assertGreater(len(set(indices)), 1)

    def test_jepa_returns_the_minimum_cost_chunk_in_bounds(self):
        obs = np.array([0.0, 0.0])
        goal = np.array([0.3, 0.7])
        scored = []

        def scorer(current, target, actions):
            scored.append(actions)
            return terminal_latent_mse(current + actions.sum(axis=1), target)

        plan = make_planner("jepa").plan(obs, goal, scorer)
        self.assertEqual(len(scored), 1)
        self.assertEqual(plan.candidates.dtype, np.float32)
        self.assertTrue(np.all(plan.candidates >= np.array([-1, 0.1], dtype=np.float32)))
        self.assertTrue(np.all(plan.candidates <= np.array([1, 0.9], dtype=np.float32)))
        expected = ((obs + scored[0].sum(axis=1) - goal) ** 2).mean(axis=1)
        np.testing.assert_allclose(plan.costs, expected)
        np.testing.assert_array_equal(plan.actions, scored[0][np.argmin(expected), :2])

    def test_invalid_costs_are_ineligible_and_invalid_batches_raise(self):
        planner = make_planner("jepa", candidates=4)
        result = planner.plan(None, None, lambda *args: [np.nan, -np.inf, 1, 1])
        self.assertEqual(result.selected_index, 2)
        np.testing.assert_array_equal(result.costs, [np.inf, np.inf, 1, 1])
        np.testing.assert_array_equal(result.ranked_indices, [2, 3])
        for raw in ([np.nan] * 4, np.zeros((4, 1)), [1, 2], ["1"] * 4, [True] * 4):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                planner.plan(None, None, lambda *args: raw)
        with self.assertRaises(ValueError):
            planner.plan(None, None)

    def test_cem_retains_previous_winner_and_refits_bounded_proposals(self):
        populations = []
        scores = []

        def scorer(current, goal, batch):
            populations.append(batch.copy())
            cost = ((batch - goal) ** 2).sum(axis=(1, 2))
            scores.append(cost)
            return cost

        config = {"cem_iterations": 4, "elite_fraction": 0.125}
        goal = np.array([0.2, 0.6])
        result = make_planner("cem", **config).plan(None, goal, scorer)
        self.assertEqual(len(populations), 4)
        np.testing.assert_allclose(result.best_costs, [s.min() for s in scores])
        self.assertTrue(np.all(np.diff(result.best_costs) <= 0))
        self.assertEqual(result.ranked_indices[0], result.selected_index)
        for i in range(1, len(populations)):
            previous_best = populations[i - 1][np.argmin(scores[i - 1])]
            np.testing.assert_array_equal(populations[i][0], previous_best)
            self.assertTrue(np.all(populations[i] >= np.array([-1, 0.1], dtype=np.float32)))
            self.assertTrue(np.all(populations[i] <= np.array([1, 0.9], dtype=np.float32)))
            self.assertEqual(populations[i].shape, (16, 3, 2))
        self.assertLess(scores[-1].min(), scores[0].min())
        np.testing.assert_array_equal(result.sequence, populations[-1][np.argmin(scores[-1])])
        replay = make_planner("cem", **config).plan(None, goal, scorer)
        np.testing.assert_array_equal(result.sequence, replay.sequence)

    def test_one_cem_round_matches_jepa(self):
        def score(current, goal, batch):
            return np.abs(batch).sum(axis=(1, 2))

        expected = make_planner("jepa").plan(None, None, score)
        actual = make_planner("cem", cem_iterations=1).plan(None, None, score)
        np.testing.assert_array_equal(actual.actions, expected.actions)
        np.testing.assert_array_equal(actual.costs, expected.costs)

    def test_goal_cost_over_all_latent_coordinates_and_shape_checks(self):
        predictions = np.array([[[1, 2], [3, 4]], [[2, 5], [4, 5]]], dtype=np.float16)
        np.testing.assert_allclose(terminal_latent_mse(predictions, predictions[0]), [0, 3])
        with self.assertRaises(ValueError):
            terminal_latent_mse(predictions, predictions[0, 0])
        with self.assertRaises(ValueError):
            terminal_latent_mse(predictions, np.full((2, 2), np.nan))

    def test_invalid_configuration_and_bounds(self):
        for options in ({"horizon": 0}, {"chunk_size": 4}, {"candidates": 0}, {"elite_fraction": 0}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                make_planner("jepa", **options)
        with self.assertRaises(ValueError):
            make_planner("cem", candidates=1)
        config = PlannerConfig("single", 1, 1, 1)
        for low, high in (([], []), ([0], [1, 2]), ([1], [0]), ([0], [np.inf])):
            with self.subTest(low=low, high=high), self.assertRaises(ValueError):
                Planner(config, low, high, np.random.default_rng(0))
