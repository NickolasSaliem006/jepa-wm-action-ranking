"""Small CPU fixture with known dynamics for checking the planning pipeline."""

import numpy as np

from src.evaluation.runner import Transition


class ToyReach:
    action_low = np.full(2, -1.0, dtype=np.float32)
    action_high = np.full(2, 1.0, dtype=np.float32)
    step_size = 0.15

    def reset(self, seed: int) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        self.position = rng.uniform(-0.8, -0.4, size=2)
        self.goal = rng.uniform(0.4, 0.8, size=2)
        return self.position.copy(), self.goal.copy()

    def step(self, action: np.ndarray) -> Transition:
        if np.any(action < self.action_low) or np.any(action > self.action_high):
            raise ValueError("action exceeds toy environment bounds")
        self.position = self.position + self.step_size * action
        distance = float(np.linalg.norm(self.position - self.goal))
        return Transition(self.position.copy(), distance <= 0.1, False, False, distance)


def toy_goal_cost(observation, goal, candidates):
    """Squared terminal goal error under the toy system's analytic dynamics."""
    terminal = observation + ToyReach.step_size * candidates.sum(axis=1)
    return np.mean((terminal - goal) ** 2, axis=1)
