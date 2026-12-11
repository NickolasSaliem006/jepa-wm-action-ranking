from collections.abc import Callable
from dataclasses import dataclass
from math import ceil
from numbers import Integral, Real

import numpy as np


# A scorer sees the complete batch for one observation/goal pair. Lower is better.
CandidateScorer = Callable[[object, object, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class PlannerConfig:
    method: str
    candidates: int
    horizon: int
    chunk_size: int
    cem_iterations: int = 3
    elite_fraction: float = 0.1
    min_std_fraction: float = 0.01

    def __post_init__(self):
        if self.method not in ("single", "random", "jepa", "cem"):
            raise ValueError(f"unknown planner method {self.method!r}")
        for name in ("candidates", "horizon", "chunk_size", "cem_iterations"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.chunk_size > self.horizon:
            raise ValueError("chunk_size must be at most horizon")
        if self.method == "cem" and self.cem_iterations > 1 and self.candidates < 2:
            raise ValueError("CEM refinement needs an incumbent and at least one new proposal")
        for name in ("elite_fraction", "min_std_fraction"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not 0 < value <= 1:
                raise ValueError(f"{name} must be in (0, 1]")


@dataclass(frozen=True, eq=False)
class PlanResult:
    """The final population, its costs (when scored), and the chosen prefix."""

    candidates: np.ndarray
    selected_index: int
    chunk_size: int
    costs: np.ndarray | None
    best_costs: tuple[float, ...] = ()

    @property
    def ranked_indices(self) -> np.ndarray | None:
        """Final feasible candidates, cheapest first, breaking ties by input order."""
        if self.costs is None:
            return None
        valid = np.flatnonzero(np.isfinite(self.costs))
        return valid[np.argsort(self.costs[valid], kind="stable")]

    @property
    def sequence(self) -> np.ndarray:
        return self.candidates[self.selected_index]

    @property
    def actions(self) -> np.ndarray:
        return self.sequence[: self.chunk_size]


def terminal_latent_mse(predictions: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Mean squared error per candidate over all terminal latent coordinates.

    Supply the final predicted latent for each sequence, with shape (N, ...).
    The goal latent has exactly the trailing shape, without a batch axis.
    """
    predictions = np.asarray(predictions)
    target = np.asarray(target)
    if predictions.ndim < 1 or predictions.shape[1:] != target.shape or not target.size:
        raise ValueError("expected terminal latents (N, ...) and a nonempty goal latent (...)")
    if not np.isrealobj(predictions) or not np.isrealobj(target):
        raise ValueError("latents must be real-valued")
    if not np.all(np.isfinite(target)):
        raise ValueError("goal latent must be finite")
    dtype = np.result_type(predictions.dtype, target.dtype, np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        delta = np.subtract(predictions, target, dtype=dtype)
        np.square(delta, out=delta)
        return delta.mean(axis=tuple(range(1, predictions.ndim)))


class Planner:
    """Sample and select one sequence. Create a seeded instance per episode."""

    def __init__(self, config: PlannerConfig, action_low, action_high, rng: np.random.Generator):
        self.config = config
        self.low = np.array(action_low, dtype=np.float32, copy=True)
        self.high = np.array(action_high, dtype=np.float32, copy=True)
        if self.low.ndim != 1 or not self.low.size or self.low.shape != self.high.shape:
            raise ValueError("action bounds must be equal-length, nonempty vectors")
        if not (np.isfinite(self.low).all() and np.isfinite(self.high).all()):
            raise ValueError("action bounds must be finite")
        if np.any(self.low > self.high):
            raise ValueError("each action lower bound must be at most its upper bound")
        self.rng = rng
        # An M2 index draw should never shift the proposal stream relative to M3.
        self.selection_rng = np.random.default_rng(rng.integers(2**63))

    def plan(
        self, observation: object, goal: object, scorer: CandidateScorer | None = None
    ) -> PlanResult:
        config = self.config
        ranked = config.method in ("jepa", "cem")
        if ranked and scorer is None:
            raise ValueError(f"{config.method} requires a candidate scorer")
        count = 1 if config.method == "single" else config.candidates
        shape = (count, config.horizon, len(self.low))
        candidates = self.rng.uniform(self.low, self.high, size=shape).astype(np.float32)
        costs = None
        best_costs = []
        if ranked:
            rounds = config.cem_iterations if config.method == "cem" else 1
            for iteration in range(rounds):
                costs = self._costs(scorer(observation, goal, candidates), count)
                chosen = int(np.argmin(costs))
                best_costs.append(float(costs[chosen]))
                if iteration + 1 < rounds:
                    candidates = self._refine(candidates, costs)
        elif config.method == "random":
            chosen = int(self.selection_rng.integers(count))
        else:
            chosen = 0
        return PlanResult(candidates, chosen, config.chunk_size, costs, tuple(best_costs))

    @staticmethod
    def _costs(raw: np.ndarray, count: int) -> np.ndarray:
        raw = np.asarray(raw)
        if raw.shape != (count,) or raw.dtype.kind not in "fiu":
            raise ValueError(f"scorer must return {count} real costs with shape ({count},)")
        costs = raw.astype(np.float64)
        finite = np.isfinite(costs)
        if not np.any(finite):
            raise ValueError("scorer returned no finite candidate costs")
        costs[~finite] = np.inf
        return costs

    def _refine(self, candidates: np.ndarray, costs: np.ndarray) -> np.ndarray:
        # Stable ordering makes ties reproducible and preserves the incumbent on a tie.
        elite_count = min(ceil(len(costs) * self.config.elite_fraction), np.isfinite(costs).sum())
        elite = candidates[np.argsort(costs, kind="stable")[:elite_count]]
        mean = elite.mean(axis=0, dtype=np.float64)
        width = self.high.astype(np.float64) - self.low
        std = np.maximum(elite.std(axis=0, dtype=np.float64), self.config.min_std_fraction * width)
        population = np.empty_like(candidates)
        population[0] = elite[0]
        samples = self.rng.normal(mean, std, size=population[1:].shape)
        population[1:] = np.clip(samples, self.low, self.high)
        return population
