"""List the study matrix or run one job in a configured Meta-World environment."""

import argparse
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

from src.evaluation.runner import CudaProfiler, run_episode
from src.planners import PlannerConfig

ROOT = Path(__file__).resolve().parents[1]


def jobs(study):
    defaults = study["planner"]
    for section in ("primary", "sweep", "secondary"):
        spec = study[section]
        if section == "sweep":
            settings = [
                (f"sweep-n{n}-h{h}", dict(defaults, candidates=n, horizon=h, method="jepa"))
                for n in spec["candidates"] for h in spec["horizons"]
            ]
        else:
            settings = []
            for method in spec["methods"]:
                candidates = 1 if method == "single" else defaults["candidates"]
                settings.append((f"{section}-{method}", dict(defaults, method=method, candidates=candidates)))
            settings.append((f"{section}-cem", dict(defaults, method="cem", **study["cem_extension"])))
        for name, planner in settings:
            yield {
                "id": name, "task": spec["task"], "first_seed": spec["first_seed"],
                "episodes": spec["episodes"], "planner": asdict(PlannerConfig(**planner)),
                "extension": planner["method"] == "cem",
                "requires_compatibility_check": spec.get("requires_compatibility_check", False),
            }


def run(args, job, study, config_hash):
    from src.adapters.metaworld import MetaWorldReach

    config = PlannerConfig(**job["planner"])
    seeds = range(job["first_seed"], job["first_seed"] + job["episodes"])
    if args.seed is not None:
        if args.seed not in seeds:
            raise ValueError(f"seed must be in [{seeds.start}, {seeds.stop - 1}] for {job['id']}")
        seeds = [args.seed]
    if args.probe is not None and (config.method != "jepa" or not 2 <= args.probe <= config.candidates):
        raise ValueError("--probe requires a one-shot JEPA job and 2..N candidates")
    if args.output.exists():
        raise FileExistsError(f"choose a new output path; {args.output} already exists")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    execution = study["execution"]
    if execution["actions_per_model_step"] != 5:
        raise ValueError("the released Meta-World model and study use five primitive controls per step")
    scorer, profiler = None, None
    checkpoint_id = "unused/baseline"
    software = {"python": platform.python_version(), "numpy": np.__version__}
    for package in ("metaworld", "gymnasium", "mujoco"):
        software[package] = importlib.metadata.version(package)
    metadata = {"device": "cpu", "software": software}
    if config.method in {"jepa", "cem"}:
        from src.adapters.jepa import CHECKPOINT_SHA256, UPSTREAM_COMMIT, load_scorer
        import torch

        if args.upstream is None or args.checkpoint is None:
            raise ValueError("ranked jobs require --upstream and --checkpoint (see docs/setup.md)")
        scorer = load_scorer(args.upstream, args.checkpoint, args.device, study["inference_batch_size"])
        checkpoint_id = f"sha256:{CHECKPOINT_SHA256}"
        metadata.update(device=args.device, upstream_commit=UPSTREAM_COMMIT,
                        inference_batch_size=study["inference_batch_size"])
        software["torch"] = str(torch.__version__)
        if torch.device(args.device).type == "cuda":
            profiler = CudaProfiler(args.device)
            metadata["gpu"] = torch.cuda.get_device_name(args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def make_env():
        return MetaWorldReach(job["task"])

    env = make_env()
    try:
        if args.probe is None:
            # Exclude first-call initialization. The measured episode resets its
            # environment and planner RNG even when this job has only one seed.
            run_episode(env, config, seed=999_999, max_env_steps=1, task=job["task"],
                        checkpoint_id=checkpoint_id, commit=commit, scorer=scorer,
                        actions_per_model_step=execution["actions_per_model_step"], profiler=profiler)
        with args.output.open("x", encoding="utf-8") as stream:
            for seed in seeds:
                if args.probe is None:
                    record = run_episode(env, config, seed=seed, task=job["task"], checkpoint_id=checkpoint_id,
                                         commit=commit, scorer=scorer, profiler=profiler, **execution)
                    record["record_type"] = "episode"
                else:
                    from datetime import datetime, timezone
                    from src.evaluation.validity import probe_initial_ranking

                    record = probe_initial_ranking(make_env, scorer, config, seed, sample_size=args.probe,
                                                   **execution)
                    record.update(record_type="predictive_validity", timestamp=datetime.now(timezone.utc).isoformat(),
                                  task=job["task"], method=config.method, seed=seed, checkpoint_id=checkpoint_id,
                                  commit=commit, config={"planner": asdict(config), "execution": execution})
                record.update(job=job["id"], study_sha256=config_hash, **metadata)
                print(json.dumps(record, allow_nan=False), file=stream, flush=True)
    finally:
        env.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "study.json")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="print one JSON record per job")
    launch = sub.add_parser("run", help="execute one job and write an exclusive JSONL log")
    launch.add_argument("job")
    launch.add_argument("--seed", type=int, help="run only this seed within the job's cohort")
    launch.add_argument("--output", type=Path, required=True)
    launch.add_argument("--upstream", type=Path, help="checkout of the pinned JEPA-WMs source")
    launch.add_argument("--checkpoint", type=Path, help="released jepa_wm_metaworld.pth.tar")
    launch.add_argument("--device", default="cuda:0")
    launch.add_argument("--probe", type=int, metavar="K", help="audit K candidates per initial state")
    args = parser.parse_args(argv)
    raw_config = args.config.read_bytes()
    study = json.loads(raw_config)
    matrix = {j["id"]: j for j in jobs(study)}
    if args.command == "list":
        for job in matrix.values():
            print(json.dumps(job))
    elif args.job not in matrix:
        parser.error(f"unknown job {args.job}; see 'list'")
    else:
        try:
            run(args, matrix[args.job], study, hashlib.sha256(raw_config).hexdigest())
        except (ValueError, OSError, ImportError, importlib.metadata.PackageNotFoundError) as exc:
            parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
