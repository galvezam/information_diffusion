# Preserved GNN benchmark

Snapshot created December 1, 2026. Open [gnn.html](../gnn.html) for the model,
protocol, plots, and limitations. These compact files are intentionally tracked;
the report runner **never overwrites this folder**. Preserve future runs under a
separately named snapshot.

The primary sample matches the preserved heuristic experiment: 5,000 nodes,
graph seed 42, first-RT labels, hour-24 initialization, fitting information through
hour 72, and cumulative scoring at boundaries 73–168. GNN training uses
transitions h=24–47, validation selection h=48–59, and separate logit-offset
calibration h=60–71. There is no refit after calibration. Each learned model runs
50 autonomous simulations without later observed-state updates.

- `metrics.csv`, `curves.csv`, `milestones.csv`: primary-sample autonomous results.
- `selected_parameters.csv`, `parameter_search.csv`, `training_history.csv`:
  selected checkpoints, weight-decay search, losses, and calibration offsets.
- `one_step_metrics.csv`, `calibration.csv`, `one_step_hourly.csv`: separately
  labeled observed-state prediction diagnostics. Calibration-period scores are
  in-sample for the offset; test-period scores are held out from fitting.
- `heuristic_comparison.csv`: primary-sample metrics with the verified preserved
  IC/LT reference. The learned models allow background arrivals; IC/LT do not.
- `sample_metrics.csv`, `sample_one_step_metrics.csv`,
  `sample_selected_parameters.csv`: sensitivity checks for graph seeds 42, 7, 21.
- `sample-7/curves.csv`, `sample-21/curves.csv`: other samples' autonomous curves.
- `manifest.json`, `sample_manifests.json`: exact configuration, input/source
  hashes, ordered-node hashes, graph metadata, and numerical package versions.

GNN primary-sample cumulative RMSE is **940.3402 users**, versus **1013.6473** for
plain logistic regression and **792.8814** for preserved IC. GNN final-size error
is **+177.12 users**. Plain logistic regression has lower rollout RMSE on graph
seeds 7 and 21. Primary-sample GNN one-step AP is **0.0057822**, below prevalence
**0.0090723**, and ROC AUC is **0.29157**. A closer final size does not establish
accurate local adoption ranking or timing. Use the CSVs' full precision when
comparing results.

All curves share the hour-24 origin. Training uses later early observations, so
this is retrospective continuation, not a forecast issued at hour 24. The week
was already inspected during heuristic work. These are exploratory comparisons,
and overlapping samples from one event do not establish generalization. The
10th–90th percentile bands describe simulation randomness only. `test_speed` is
a predicted average rate, not an error score. Missing milestones mean the mean
curve did not reach the threshold by the final boundary.

The legacy heuristic manifest has no ordered-node hash. The loader verifies its
exact shared sampling code, input hashes, sample seed/size, graph metadata, and
observed curve before displaying its reference. New GNN manifests record node
ordering explicitly. Check those fingerprints and observation access before
reusing results in synthesis; never compare observed-state one-step scores to
autonomous rollout scores.

Full weights, sampled users, simulation draws, and PNGs are omitted from this
compact snapshot and remain in ignored `../results/`. Rebuild them with
`uv run python experiments/gnn/run.py --export` from the repository root.
