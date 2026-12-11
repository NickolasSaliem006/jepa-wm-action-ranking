"""Run synthetic CPU episodes with an analytic scorer and emit JSON Lines."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import subprocess
import sys

from src.adapters.smoke import ToyReach, toy_goal_cost
from src.evaluation.runner import run_episode
from src.planners import PlannerConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("single", "random", "jepa", "cem"), default="jepa")
    parser.add_argument("--seed", type=int, default=0, help="First matched episode seed")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--candidates", type=int, default=64, help="Pool size for random, jepa and cem")
    parser.add_argument("--chunk-size", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--output", type=Path, help="New JSONL file (default is stdout)")
    args = parser.parse_args()
    if args.episodes < 1 or args.seed < 0:
        parser.error("--episodes must be positive and --seed must be nonnegative")
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            text=True,
        ).strip()
        config = PlannerConfig(
            method=args.method,
            candidates=1 if args.method == "single" else args.candidates,
            horizon=args.horizon,
            chunk_size=args.chunk_size,
        )
    except (OSError, subprocess.CalledProcessError, ValueError) as exc:
        parser.error(str(exc))

    stream = nullcontext(sys.stdout)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        try:
            stream = args.output.open("x", encoding="utf-8")
        except FileExistsError:
            parser.error(f"output already exists: {args.output}")
    with stream as output:
        for seed in range(args.seed, args.seed + args.episodes):
            record = run_episode(
                ToyReach(),
                config,
                seed=seed,
                max_env_steps=args.max_steps,
                task="synthetic-toy-reach",
                checkpoint_id="none/analytic-toy-dynamics",
                commit=commit,
                scorer=toy_goal_cost,
            )
            print(json.dumps(record, allow_nan=False), file=output)


if __name__ == "__main__":
    main()
