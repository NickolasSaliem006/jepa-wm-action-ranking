# Short-horizon action ranking with JEPA-WMs

Can a frozen world model choose a better action sequence than random selection? This project compares four planners on Meta-World reach tasks. They share the same action bounds, execution loop and episode seeds.

| Method | How it chooses an action chunk |
| --- | --- |
| M1 · `single` | Sample one sequence |
| M2 · `random` | Select a random member of the candidate pool |
| M3 · `jepa` | Minimize predicted terminal goal cost |
| M4 · `cem` | Refine the proposal distribution with JEPA scores over several rounds |

## Quick start

From the repository root, use Python 3.10 or later in a virtual environment.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m src.evaluation.smoke --method jepa --episodes 2 --output runs/toy.jsonl
python -m src.experiments list
```

The smoke command uses a 2-D simulator with known dynamics. Its output checks the pipeline only. Install the [simulator and model dependencies](docs/setup.md) for real episodes. Output files must have new names to prevent accidental overwrites.

## Team handoff

| Owner | Starting point | Next deliverable |
| --- | --- | --- |
| 1 · Integration | [Adapters](src/adapters) and [setup](docs/setup.md) | Reproduce the official baseline and record environment and checkpoint details |
| 2 · Planning | [Planner](src/planners/planner.py), [method](docs/architecture.md) and [study matrix](configs/study.json) | Review defaults with the team before production runs |
| 3 · GPU experiments | [Runner](src/experiments.py), [run instructions](docs/experiments.md) and [results](results) | Execute matched trials, verify coverage and export tables |
| 4 · Reporting | [Report outline](docs/report.md) and [slides outline](docs/presentation.md) | Build figures and conclusions from verified logs |

The primary study uses `mw-reach-wall`. It includes three required methods and nine one-shot ranking configurations. CEM is an optional extension. Run `mw-reach` after checking compatibility. The repository contains no benchmark claims. Keep raw logs, weights, datasets and videos outside Git.
