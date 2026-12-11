"""Execute a planner against a task adapter and return one JSON-compatible record."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from time import perf_counter_ns
from typing import Any, Protocol

import numpy as np

from src.planners import CandidateScorer, Planner, PlannerConfig


@dataclass(frozen=True)
class Transition:
    """Task adapter output after a single primitive simulator action."""

    observation: Any
    success: bool
    terminated: bool
    truncated: bool
    goal_distance: float


class Environment(Protocol):
    """Bounds apply to one primitive action. Reset returns observation and goal."""

    action_low: np.ndarray
    action_high: np.ndarray

    def reset(self, seed: int) -> tuple[Any, Any]: ...
    def step(self, action: np.ndarray) -> Transition: ...


class CudaProfiler:
    """Measure synchronized latency and episode peak allocated bytes on one GPU."""

    def __init__(self, device: str = "cuda:0"):
        import torch

        self.device = torch.device(device)
        self.cuda = torch.cuda

    def synchronize(self) -> None:
        self.cuda.synchronize(self.device)

    def reset_peak(self) -> None:
        self.cuda.reset_peak_memory_stats(self.device)

    def peak_bytes(self) -> int:
        return self.cuda.max_memory_allocated(self.device)


def run_episode(
    env: Environment,
    config: PlannerConfig,
    *,
    seed: int,
    max_env_steps: int,
    task: str,
    checkpoint_id: str,
    commit: str,
    actions_per_model_step: int = 1,
    scorer: CandidateScorer | None = None,
    profiler: CudaProfiler | None = None,
) -> dict:
    """Reset the task, then repeatedly select and execute a bounded action chunk.

    Supply the same episode seed to every method for a matched initial condition.
    The planner owns a separate RNG, so its proposal budget cannot affect reset.
    A task adapter supplies the native success flag and a physical goal distance.
    Attach CudaProfiler when evaluating a GPU model in a dedicated process.
    """
    for name, value in (("task", task), ("checkpoint_id", checkpoint_id), ("commit", commit)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a nonempty string")
    for name, value, minimum in (
        ("seed", seed, 0),
        ("max_env_steps", max_env_steps, 1),
        ("actions_per_model_step", actions_per_model_step, 1),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")

    timestamp = datetime.now(timezone.utc).isoformat()
    observation, goal = env.reset(int(seed))
    low, high = np.asarray(env.action_low), np.asarray(env.action_high)
    if low.ndim != 1 or high.shape != low.shape or low.size == 0:
        raise ValueError("env bounds must be matching nonempty primitive action vectors")

    # Each model step packs consecutive primitive controls for the checkpoint.
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
    planner = Planner(
        config,
        np.tile(low, actions_per_model_step),
        np.tile(high, actions_per_model_step),
        rng,
    )
    if profiler is not None:
        profiler.synchronize()
        profiler.reset_peak()

    decisions = []
    env_steps = 0
    stop_reason = None
    while stop_reason is None:
        if profiler is not None:
            profiler.synchronize()
        start = perf_counter_ns()
        plan = planner.plan(observation, goal, scorer)
        if profiler is not None:
            profiler.synchronize()
        latency_ms = (perf_counter_ns() - start) / 1_000_000
        decision = {
            "start_env_step": env_steps,
            "selected_index": int(plan.selected_index),
            "sequences_scored": len(plan.best_costs) * len(plan.candidates),
            "best_cost_by_round": list(plan.best_costs),
            "selected_predicted_cost": (
                None if plan.costs is None else float(plan.costs[plan.selected_index])
            ),
            "latency_ms": latency_ms,
        }
        for action in plan.actions.reshape(-1, low.size):
            transition = env.step(action)
            observation = transition.observation
            env_steps += 1
            if transition.success:
                stop_reason = "success"
            elif transition.terminated:
                stop_reason = "terminated"
            elif transition.truncated:
                stop_reason = "truncated"
            elif env_steps >= max_env_steps:
                stop_reason = "step_limit"
            if stop_reason is not None:
                break
        decision["end_env_step"] = env_steps
        decisions.append(decision)

    distance = float(transition.goal_distance)
    if not np.isfinite(distance) or distance < 0:
        raise ValueError("task adapter must supply a finite, nonnegative final goal distance")
    latencies = [decision["latency_ms"] for decision in decisions]
    return {
        "timestamp": timestamp,
        "commit": commit,
        "task": task,
        "method": config.method,
        "seed": int(seed),
        "checkpoint_id": checkpoint_id,
        "config": {
            "planner": {
                name: value.item() if isinstance(value, np.generic) else value
                for name, value in asdict(config).items()
            },
            "execution": {
                "actions_per_model_step": int(actions_per_model_step),
                "max_env_steps": int(max_env_steps),
            },
        },
        "success": bool(transition.success),
        "final_goal_distance": distance,
        "env_steps": env_steps,
        "stop_reason": stop_reason,
        "terminated": bool(transition.terminated),
        "truncated": bool(transition.truncated),
        "planning_latency_median_ms": float(np.median(latencies)),
        "planning_latency_p95_ms": float(np.percentile(latencies, 95)),
        "peak_gpu_memory_bytes": None if profiler is None else int(profiler.peak_bytes()),
        "decisions": decisions,
    }
