# GPU run sheet · Member 3

Use the [setup guide](setup.md) and review the [experiment protocol](architecture.md). Record the clean project commit and package versions before launch. On a headless Linux worker, activate the environment and run from the repository root. Set `JEPA_SOURCE`, `JEPA_WEIGHTS` and `TORCH_HOME` if the lab stores models on shared storage.

```bash
python -m src.experiments list
bash scripts/run_job.sh primary-single runs/check-single.jsonl --seed 0
bash scripts/run_job.sh primary-random runs/check-random.jsonl --seed 0
bash scripts/run_job.sh primary-jepa runs/check-jepa.jsonl --seed 0
bash scripts/run_job.sh primary-jepa runs/check-validity.jsonl --seed 0 --probe 8
```

The first three commands after listing jobs exercise the same starting seed. Inspect the first decision, terminal signal, distances and resource fields. The probe records a separate open-loop audit. On Windows use the equivalent `python -m src.experiments run` command in the setup guide.

## Scheduling template

Request one GPU per ranked job through the lab scheduler. Use the job ID printed by the manifest and a unique output file. Example for one complete sweep cell on an allocated worker:

```bash
bash scripts/run_job.sh sweep-n64-h3 runs/sweep-n64-h3.jsonl
```

- Omit `--seed` to run a whole cohort. For separate workers, use one seed per output path. Keep pilots and reruns separate from production files.
- Run the three primary methods and nine sweep cells first. CEM consumes a larger inference budget. Label it separately. Confirm goal images, action packing, finite scores and success telemetry on `mw-reach` before scheduling the secondary cohort.
- Use the same GPU type, software versions, checkpoint and inference batch size for comparisons. Record the scheduler job ID, environment lock, Git SHA, config SHA-256 and raw-log location in the run register below.
- A failed job can leave a partial file. Read complete JSON lines, check for missing seeds, then rerun missing seeds to fresh files. Reject duplicate job/seed pairs within each record type before aggregation.
- Validate seed coverage, finite distances, complete step accounting and stopping reasons. For CEM, check the best cost by round and total scored sequences. Keep synthetic data and probes out of the episode table.

| Job / cohort | Scheduler ID | Revision and config | Package lock | Raw logs | Coverage / exclusions |
| --- | --- | --- | --- | --- | --- |

Publish verified summaries using the [results schema](../results/README.md).
