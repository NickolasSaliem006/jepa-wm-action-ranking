# Planner design and experiment protocol

The study asks whether a frozen world model can choose better actions than chance from the same proposals. The model receives an image and proprioception. Only the evaluation code sees simulator success and distance.

```mermaid
flowchart LR
    E[Meta-World reset or step] --> O[Current RGB and proprioception]
    G[Same-seed expert goal] --> F[Frozen encoder]
    O --> F
    P[Bounded action samples] --> W[Frozen predictor]
    F --> W
    W --> R[Terminal cost and ranking]
    R -->|CEM refinement| P
    R --> A[Execute selected prefix]
    P -->|Single or random| A
    A --> E
    A --> L[Decision and episode log]
```

## Integration contract

- `MetaWorldReach.reset(seed)` returns a fresh observation and fixed goal. A separate scripted expert runs for up to 100 controls from the same seeded state. The agent takes one zero control before planning. Each frame holds CHW uint8 RGB (3,224,224) from corner2 and four raw proprioceptive values. The expert actions never enter the candidate pool.
- `Planner.plan(observation, goal, scorer)` samples float32 controls independently within the environment bounds. In Meta-World each model step packs five consecutive 4-D controls. Shape (N,H,20) preserves time order. The runner tiles the primitive bounds five times. The scorer normalizes each 4-D vector using the release statistics, then sends (H,batch,20) to the predictor.
- The scorer returns one lower-is-better cost per sequence in input order. It encodes a goal once per episode and a fresh observation once per decision. Adapters must return new objects when data changes. Inference uses frozen weights and batches of 16. For candidate i the cost is **MSE(visualᵢ at H, goal visual) + 0.1 × MSE(proprioᵢ at H, goal proprio)**. Each MSE averages all latent coordinates of that modality. Only the terminal state counts.
- `PlanResult.sequence` is the full selected plan. `actions` is its executable prefix. `ranked_indices` returns finite final candidates in stable cost order, or None for unscored methods. Nonfinite scores are ineligible. An entirely invalid population raises an error.
- `run_episode` executes up to three model steps (15 controls), then replans from the latest observation. It checks success, termination, truncation and the 100-control budget after every control. The warmup control is outside that budget. Every method uses the same stopping rule.

## Selection and cost budget

| Method | Selection | Sequences scored per default decision |
| --- | --- | ---: |
| M1 single | Draw and execute one proposal | 0 |
| M2 random | Draw 128 and choose a uniform index | 0 |
| M3 jepa | Choose the lowest cost among 128 | 128 |
| M4 cem, optional | Score three populations of 128 | 384 |

M1 and M2 have the same marginal action distribution under independent uniform proposals. M2 controls for generating the pool. M2 and M3 share proposals at matching decision indices because random selection uses a separate RNG. After different controls their states may diverge. The seed fixes initial conditions and proposal streams. Floating-point rendering and inference can vary across machines.

CEM starts with the same uniform population as M3. Each refinement fits a diagonal Gaussian to the best ceil(0.1 × N) finite samples, capped by the available finite count. Standard deviation has a floor of 1% of each action range. Keep the winner, draw N−1 new sequences and clip to bounds. The last population determines the action. Log the best cost per round and count all scores, including the retained winner.

## Study matrix

[study.json](../configs/study.json) holds the proposed defaults. Review them with the integration and GPU owners before the full run.

| Phase | Task | Methods | Matched seeds | Required episodes |
| --- | --- | --- | --- | ---: |
| Primary | mw-reach-wall | M1–M3, H=6 | 0–99 | 300 |
| Sweep | mw-reach-wall | M3, N ∈ {64,128,300} × H ∈ {3,6,9} | 1000–1049 per cell | 450 |
| Conditional | mw-reach | M1–M3, H=6 | 2000–2049 | 150 |

The optional CEM jobs add 100 primary and 50 conditional episodes. Keep these separate from the required comparison. The primary and sweep cohorts are disjoint even at N=128, H=6. A full H=6 prediction spans 30 controls. H=3 executes the entire plan before replanning.

## Measurement

Use the simulator success signal and final TCP-to-target distance in metres. Report the fraction successful and mean final distance over matched seeds. Pool decision latencies within each job for median and P95. Timing covers proposal generation, scoring, selection and CUDA synchronization. It excludes simulator stepping, environment setup and the discarded warmup episode. Report maximum peak allocated GPU bytes per job. CPU baselines have no GPU measurement.

For predictive validity, `--probe K` samples K distinct indices independently of scores at the first decision. Replay each sequence from a fresh matched reset for all 5H controls, continuing past success unless the simulator ends. Verify the physical state, target, bounds and proprioception exactly. Camera values allow one intensity level of rounding. Compute within-seed Spearman correlation of predicted cost and terminal physical distance using average tie ranks. Positive correlation means the ordering agrees. Exclude incomplete or nonfinite pairs and report their counts. Constant ranks or fewer than two pairs give an undefined correlation. Keep these audits separate from closed-loop success and timing.

This project uses its own search budgets, matched seeds and early stopping. Reproducing the official upstream evaluation is a separate integration check.
