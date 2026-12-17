# Class presentation results

These compact exports preserve the runs used in slides 4 and 9–13 of the final
deck. The original code was on the simple-microscopic-gnn branch. The runners
now live in experiments/microscopic and write to its ignored results directory.

- Slide 9 uses curves.csv. Pool the three ensembles before computing RMSE
  over boundaries 73–168. See aggregate_metrics.csv and baseline_selected.csv.
- Slide 10 uses the observed hourly differences in the main continuation data.
- Slides 11–13 use sensitivity.csv. Score each 30-draw ensemble over boundaries
  97–120 before averaging over the nine graph and training seed pairs.
  Pair wins by both seeds. Coverage and synthetic controls are recorded separately.

The saved sensitivity run predates minor source revisions. The graph-42,
training-seed-42 case and all synthetic scores were reproduced at the branch tip.
