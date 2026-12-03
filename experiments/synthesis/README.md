# Synthesis: heuristic and GNN presentation draft

Open [the presentation entry point](../../presentation.html) for brief onboarding,
or go directly to [synthesis.html](../../synthesis.html). The draft uses saved
results only and separates hour-24 continuation from matched later-origin
forecasts. All nine PNGs and their captions are in
[presentation-assets/](../../presentation-assets/).

Regenerate without training: `uv run python experiments/synthesis/build_presentation.py`.
The builder extracts six existing figures from the saved GNN report and plots
three continuation comparisons from the preserved benchmark CSVs.

## Future three-family comparison

**Planned; wait until the heuristic, GNN, and prompted-agent experiments are
established.** This folder will own the comparison notebook, runner, and
`synthesis.html` report. IC and LT are two baselines within the heuristic family.

Each individual report explains its own experiment. This report will compare all
three families under a common protocol:

- Same graph sample and node ordering, input fingerprints, adoption labels, and
  time boundaries.
- Same initial adopters and forecast origin; compare autonomous rollouts with
  autonomous rollouts. Present one-step prediction separately.
- Explicitly comparable access to external news, observed states, and other inputs.
- Shared cumulative RMSE, MAE, final-size error, spread-speed curves, milestones,
  and simulation-percentile bands, plus runtime and agent cost where relevant.
- Repeated graph samples and simulation runs before broad conclusions.

Import implementations from the experiment packages and shared evaluation from
`diffusion/`. Load preserved benchmark files only when their manifests establish
that the protocols match; otherwise rerun the families on a common configuration.
For a small prompted-agent pilot, rerun IC/LT and GNN on that same graph instead
of ranking its scores against the 5,000-user baseline.

The [heuristic benchmark](../heuristic/benchmark/README.md) and
[GNN benchmark](../gnn/benchmark/README.md) are preserved references. The latter
includes both autonomous curves and separately labeled observed-state one-step
scores, plus three graph samples. The current held-out week has already been inspected; distinguish
exploratory comparisons from any new, predeclared evaluation.

The [wave demo](../gnn/gnn.html) also compares models at matched origins 72, 84,
96, and 108 with short horizons. Its report embeds a downloadable kit of curves,
scores, feature definitions, and fingerprints. These forecasts use a different
protocol from the preserved hour-24 continuation benchmarks. Its all-week
reconstruction is an in-sample demonstration, not a held-out comparison.

[All experiments](../../README.md)
