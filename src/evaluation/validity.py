"""Compare first-decision latent costs with matched open-loop simulator rollouts."""

from collections.abc import Mapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import fields, is_dataclass
from numbers import Integral

import numpy as np

from src.planners import CandidateScorer, Planner, PlannerConfig


@contextmanager
def _environment(factory):
    env = factory()
    try:
        yield env
    finally:
        close = getattr(env, "close", None)
        if close is not None:
            close()


def _reset(env, seed):
    observation, goal = env.reset(seed)
    state = dict(observation=observation, goal=goal, low=env.action_low, high=env.action_high)
    evidence = getattr(env, "reset_evidence", None)
    if evidence is not None:
        state["evidence"] = evidence()
    return state


def _require_match(first, repeat, path="reset"):
    """Compare every leaf, including extra/missing keys and optional fields."""
    if is_dataclass(first) and type(repeat) is type(first):
        for field in fields(first):
            _require_match(getattr(first, field.name), getattr(repeat, field.name), f"{path}.{field.name}")
        return
    if isinstance(first, Mapping) and isinstance(repeat, Mapping) and first.keys() == repeat.keys():
        for key in first:
            _require_match(first[key], repeat[key], f"{path}.{key}")
        return
    if isinstance(first, (tuple, list)) and type(repeat) is type(first) and len(first) == len(repeat):
        for index, (left, right) in enumerate(zip(first, repeat)):
            _require_match(left, right, f"{path}[{index}]")
        return
    if not isinstance(first, (Mapping, tuple, list)) and not is_dataclass(first):
        if hasattr(first, "detach") and hasattr(repeat, "detach"):
            if first.dtype == repeat.dtype and first.detach().equal(repeat.detach()):
                return
        elif first is None or repeat is None:
            if first is repeat:
                return
        elif not isinstance(repeat, (Mapping, tuple, list)) and not is_dataclass(repeat):
            left, right = np.asarray(first), np.asarray(repeat)
            if left.dtype == right.dtype and np.array_equal(left, right):
                return
            # Offscreen renders of the same scene can round a color up or
            # down one level. Physical state and proprioception stay exact.
            if (path in ("reset.observation.visual", "reset.goal.visual")
                    and left.dtype == right.dtype == np.uint8
                    and left.shape == right.shape == (3, 224, 224)
                    and np.max(np.abs(left.astype(np.int16) - right)) <= 1):
                return
    raise ValueError(f"matched reset differs at {path}")


def _average_ranks(values):
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inverse]


def _spearman(predicted, actual):
    if len(actual) < 2:
        return None, "fewer_than_two_pairs"
    x, y = _average_ranks(predicted), _average_ranks(actual)
    x, y = x - x.mean(), y - y.mean()
    scale = np.linalg.norm(x) * np.linalg.norm(y)
    if scale == 0:
        return None, "constant_ranks"
    return float(np.clip(x @ y / scale, -1, 1)), None


def probe_initial_ranking(
    env_factory,
    scorer: CandidateScorer,
    config: PlannerConfig,
    seed: int,
    actions_per_model_step: int,
    max_env_steps: int,
    sample_size: int = 16,
) -> dict:
    """Audit a uniform subset of a one-shot ranking from the first observation.

    Each candidate gets a fresh simulator and the same reset seed. Task adapters
    may expose reset_evidence() to compare hidden simulator state as well.
    Spearman's rho uses full-horizon rollouts with finite predictions and gives
    ties their average rank. Positive rho means low cost predicts low distance.
    """
    if config.method != "jepa":
        raise ValueError("the initial-ranking probe requires the one-shot jepa method")
    for name, value, minimum in (
        ("seed", seed, 0), ("actions_per_model_step", actions_per_model_step, 1),
        ("max_env_steps", max_env_steps, 1), ("sample_size", sample_size, 1),
    ):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")

    seed = int(seed)
    proposal_seed, audit_seed = np.random.SeedSequence(seed).spawn(2)
    with _environment(env_factory) as env:
        state = _reset(env, seed)
        reference = deepcopy(state)
        low, high = np.asarray(state["low"]), np.asarray(state["high"])
        if low.ndim != 1 or low.size == 0 or high.shape != low.shape:
            raise ValueError("task must expose matching nonempty primitive action bound vectors")
        planner = Planner(
            config,
            np.tile(low, actions_per_model_step),
            np.tile(high, actions_per_model_step),
            np.random.default_rng(proposal_seed),
        )
        plan = planner.plan(state["observation"], state["goal"], scorer)

    count = min(int(sample_size), config.candidates)
    indices = np.random.default_rng(audit_seed).choice(config.candidates, count, replace=False)
    horizon_steps = int(config.horizon * actions_per_model_step)
    records = []
    for index in indices:
        actions = plan.candidates[index].reshape(horizon_steps, low.size)
        with _environment(env_factory) as env:
            _require_match(reference, _reset(env, seed))
            stop = "step_limit" if max_env_steps < horizon_steps else "horizon"
            for steps, action in enumerate(actions[:max_env_steps], start=1):
                transition = env.step(action)
                if transition.terminated or transition.truncated:
                    stop = "terminated" if transition.terminated else "truncated"
                    break
            distance = float(transition.goal_distance)
        if not np.isfinite(distance) or distance < 0:
            raise ValueError("task must supply a finite, nonnegative physical goal distance")
        cost = plan.costs[index]
        records.append({
            "candidate_index": int(index),
            "predicted_cost": float(cost) if np.isfinite(cost) else None,
            "goal_distance": distance,
            "env_steps": steps,
            "complete": steps == horizon_steps,
            "stop_reason": stop,
        })

    pairs = [row for row in records if row["complete"] and row["predicted_cost"] is not None]
    rho, reason = _spearman(
        [row["predicted_cost"] for row in pairs], [row["goal_distance"] for row in pairs]
    )
    complete = sum(row["complete"] for row in records)
    return {
        "seed": seed,
        "horizon_env_steps": horizon_steps,
        "n_sampled": count,
        "n_complete": complete,
        "n_incomplete": count - complete,
        "n_nonfinite": sum(row["predicted_cost"] is None for row in records),
        "n_ranked": len(pairs),
        "spearman_rho": rho,
        "undefined_reason": reason,
        "candidates": records,
    }
