import json
import unittest

import numpy as np

from src.evaluation.runner import Transition
from src.evaluation.validity import _require_match, probe_initial_ranking
from src.planners import PlannerConfig


class Reach:
    action_low = np.array([-1.0], dtype=np.float32)
    action_high = np.array([1.0], dtype=np.float32)

    def __init__(self, *, stop_after=None, stop_signal="terminated", evidence=42):
        self.stop_after = stop_after
        self.stop_signal = stop_signal
        self.evidence = evidence
        self.closed = False
        self.steps = 0

    def reset(self, seed):
        self.seed = seed
        self.x = np.random.default_rng(seed).uniform(0.0, 0.1)
        return {"x": np.array([self.x])}, {"x": 0.2}

    def reset_evidence(self):
        return {"scene": ("reach", np.array([self.evidence]))}

    def step(self, action):
        self.x += float(action[0])
        self.steps += 1
        stop = self.steps == self.stop_after
        return Transition(
            None, True, stop and self.stop_signal == "terminated",
            stop and self.stop_signal == "truncated", abs(self.x - 0.2),
        )

    def close(self):
        self.closed = True


def actual_cost(obs, goal, candidates):
    final = obs["x"] + candidates.astype(np.float64).sum(axis=(1, 2))
    return abs(final - goal["x"])


def probe(factory, scorer=actual_cost, **options):
    config = PlannerConfig("jepa", candidates=32, horizon=3, chunk_size=1)
    settings = {"seed": 12, "actions_per_model_step": 2, "max_env_steps": 10, "sample_size": 8, **options}
    return probe_initial_ranking(factory, scorer, config, **settings)


class ValidityTests(unittest.TestCase):
    def test_only_one_intensity_level_of_camera_roundoff_is_accepted(self):
        pixels = np.full((3, 224, 224), 255, dtype=np.uint8)
        reference = {"observation": {"visual": pixels}}
        _require_match(reference, {"observation": {"visual": pixels - 1}})
        for different in (pixels - 2, np.zeros_like(pixels), pixels.astype(float)):
            with self.assertRaisesRegex(ValueError, "matched reset differs"):
                _require_match(reference, {"observation": {"visual": different}})
        with self.assertRaisesRegex(ValueError, "matched reset differs"):
            _require_match({"evidence": pixels}, {"evidence": pixels - 1})

    def test_audits_an_unbiased_subset_at_full_packed_horizon_and_closes_every_env(self):
        envs = []

        def factory():
            envs.append(Reach())
            return envs[-1]

        row = probe(factory)
        self.assertEqual(row["n_sampled"], 8)
        self.assertEqual(row["n_incomplete"], 0)
        self.assertEqual(row["n_ranked"], 8)
        self.assertAlmostEqual(row["spearman_rho"], 1)
        self.assertIsNone(row["undefined_reason"])
        self.assertEqual(len({r["candidate_index"] for r in row["candidates"]}), 8)
        self.assertEqual([env.steps for env in envs], [0] + [6] * 8)
        self.assertTrue(all(env.seed == 12 and env.closed for env in envs))
        self.assertEqual(row, probe(Reach))
        json.dumps(row, allow_nan=False)

    def test_paired_subset_is_independent_of_scores(self):
        forward = probe(Reach)
        inverse = probe(Reach, scorer=lambda *args: -actual_cost(*args))
        self.assertAlmostEqual(inverse["spearman_rho"], -1)
        self.assertEqual([r["candidate_index"] for r in forward["candidates"]],
                         [r["candidate_index"] for r in inverse["candidates"]])

    def test_incomplete_excluded_but_terminal_on_final_step_is_comparable(self):
        for signal in ("terminated", "truncated"):
            with self.subTest(signal=signal):
                limits = iter([None, 1, 6, 6, 2])
                row = probe(lambda: Reach(stop_after=next(limits), stop_signal=signal), sample_size=4)
                self.assertEqual(row["n_incomplete"], 2)
                self.assertEqual(row["n_ranked"], 2)
                self.assertAlmostEqual(row["spearman_rho"], 1)
                self.assertTrue(all(r["stop_reason"] == signal for r in row["candidates"]))
        limited = probe(Reach, max_env_steps=2)
        self.assertEqual(limited["n_complete"], 0)
        self.assertIsNone(limited["spearman_rho"])
        self.assertEqual(limited["undefined_reason"], "fewer_than_two_pairs")

    def test_partial_prediction_failure_and_undefined_constant_ranks(self):
        def scorer(obs, goal, candidates):
            costs = np.ones(len(candidates))
            costs[0] = np.nan
            return costs

        row = probe(Reach, scorer=scorer, sample_size=100)
        self.assertEqual((row["n_sampled"], row["n_nonfinite"], row["n_ranked"]), (32, 1, 31))
        self.assertIsNone(row["spearman_rho"])
        self.assertEqual(row["undefined_reason"], "constant_ranks")
        json.dumps(row, allow_nan=False)

    def test_ties_receive_average_ranks(self):
        def two_groups(obs, goal, candidates):
            distance = actual_cost(obs, goal, candidates)
            return np.asarray(distance >= np.median(distance), dtype=float)

        row = probe(Reach, scorer=two_groups, sample_size=32)
        # Both equally sized tied groups split the ranks exactly at the median.
        ranks = np.arange(1, 33)
        expected = np.corrcoef(ranks, np.repeat([8.5, 24.5], 16))[0, 1]
        self.assertAlmostEqual(row["spearman_rho"], expected)

    def test_disagreed_nested_reset_or_optional_evidence_fails_and_closes(self):
        class Drifting(Reach):
            def reset(self, seed):
                obs, goal = super().reset(seed)
                goal["x"] = 0.3
                return obs, goal

        for replay in (Reach(evidence=43), Drifting()):
            envs = [Reach(), replay]
            factory = iter(envs).__next__
            with self.assertRaisesRegex(ValueError, "matched reset differs"):
                probe(factory)
            self.assertTrue(all(env.closed for env in envs))
            self.assertEqual(replay.steps, 0)
