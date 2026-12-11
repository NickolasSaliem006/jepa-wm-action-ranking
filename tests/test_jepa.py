import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None


@unittest.skipIf(torch is None, "install PyTorch to check the frozen scorer contract")
class ScorerTests(unittest.TestCase):
    def test_costs_batch_axes_preprocessing_and_frozen_mode(self):
        from src.adapters.jepa import FrozenJepaScorer

        class Model(torch.nn.Module):
            action_dim = 20
            device = torch.device("cpu")

            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(1))
                self.encoded = []
                self.unrolled = []

            def encode(self, obs):
                self.encoded.append(obs)
                return {"visual": obs["visual"][:, :, :, 0, 0].float(), "proprio": obs["proprio"]}

            def unroll(self, context, actions):
                self.unrolled.append(actions.clone())
                assert torch.is_inference_mode_enabled()
                return {
                    "visual": actions[:, :, :3] + context["visual"][0, 0],
                    "proprio": actions[:, :, -4:] + context["proprio"][0, 0],
                }

        class Preprocessor:
            def normalize_actions(self, value):
                return value - torch.tensor([1, 2, 3, 4])

        model = Model()
        scorer = FrozenJepaScorer(model, Preprocessor(), batch_size=2)
        make_obs = lambda v: {"visual": np.full((3, 224, 224), v, np.uint8), "proprio": np.full(4, v, np.float32)}
        observation, goal = make_obs(1), make_obs(5)
        candidates = np.random.default_rng(4).uniform(-1, 1, (5, 3, 20)).astype(np.float32)
        costs = scorer(observation, goal, candidates)
        normalized = candidates - np.tile([1, 2, 3, 4], 5)
        np.testing.assert_allclose(costs, ((normalized[:, -1, :3] - 4) ** 2).mean(1)
                                   + 0.1 * ((normalized[:, -1, -4:] - 4) ** 2).mean(1), rtol=1e-6)
        self.assertEqual([tuple(a.shape) for a in model.unrolled], [(3, 2, 20), (3, 2, 20), (3, 1, 20)])
        np.testing.assert_allclose(torch.cat(model.unrolled, dim=1).transpose(0, 1).numpy(), normalized, atol=3e-7)
        self.assertFalse(model.training)
        self.assertFalse(model.weight.requires_grad)
        scorer(observation, goal, candidates)
        self.assertEqual(len(model.encoded), 2)
        scorer(make_obs(2), goal, candidates)
        self.assertEqual(len(model.encoded), 3)
