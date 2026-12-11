# Does short-horizon JEPA ranking improve reach performance?

## Introduction and related work

Explain the difference between predicting a future observation and selecting a useful action. Introduce the frozen-model setting and cite the [JEPA-WMs paper and implementation](https://github.com/facebookresearch/jepa-wms) and Meta-World. State the question before presenting results.

## Methods

Use the [planner protocol](architecture.md) for the cost equation, action packing, replanning interval, matched seeds and CEM budget. Record exact revisions, task versions, hardware and any deviations. Explain why single and random have the same marginal proposal distribution.

## Results to populate from verified logs

1. Main comparison. Give seed counts, success with uncertainty, paired differences against random, final distance, latency and memory. Show optional CEM separately.
2. Sweep. Plot success and latency for the nine candidate-count and horizon pairs. Use identical axes and mark missing cells.
3. Predictive validity. Show the distribution of within-seed correlations and count undefined or incomplete cases.
4. Secondary task. Report compatibility evidence and matched results if available.

## Discussion and reproducibility

Describe representative failures with seed and log references. Discuss proposal coverage, the expert goal image, differences between latent and physical distance, and the compute cost of additional search. Link the run register and table-generation commands. Restrict conclusions to measured conditions.
