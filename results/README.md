# Processed results

Member 3 exports compact, verified summaries here. Store raw JSONL under `runs/` or external storage. A template header follows. Each row describes one job at one revision and configuration.

```csv
job,task,method,candidates,horizon,episodes,success_rate,mean_final_distance_m,latency_median_ms,latency_p95_ms,peak_gpu_bytes,commit,study_sha256,checkpoint_id
```

Use proportions in [0,1] for success. Pool individual decision times for percentiles. Leave unavailable GPU measurements empty. Keep the predictive-validity summary separate.

```csv
job,seed,n_sampled,n_complete,n_nonfinite,n_ranked,spearman_rho,undefined_reason,commit,study_sha256,checkpoint_id
```

Member 4 should link each figure to its input file, plotting command and included seeds. Keep a record of excluded or repeated trials. Never mix toy checks, warmups or pilots into the study.
