"""Optional real-renderer regression test for the two task adapters."""

from contextlib import closing
import os
import unittest

import numpy as np

from src.adapters.metaworld import MetaWorldReach


@unittest.skipUnless(os.environ.get("TEST_METAWORLD") == "1", "requires a MuJoCo rendering context")
class MetaWorldTests(unittest.TestCase):
    def test_agent_still_renders_after_expert_cleanup_and_seed_replays(self):
        for task in ("mw-reach-wall", "mw-reach"):
            with self.subTest(task=task), closing(MetaWorldReach(task)) as env:
                first, goal = env.reset(7)
                evidence = env.reset_evidence()
                transition = env.step(np.zeros(4, dtype=np.float32))
                self.assertTrue(transition.observation["visual"].any())
                self.assertTrue(np.isfinite(transition.goal_distance))
                repeat, target = env.reset(7)
                for key, value in env.reset_evidence().items():
                    np.testing.assert_array_equal(value, evidence[key])
                for a, b in ((first, repeat), (goal, target)):
                    np.testing.assert_array_equal(a["proprio"], b["proprio"])
                    np.testing.assert_allclose(a["visual"], b["visual"], atol=1, rtol=0)
