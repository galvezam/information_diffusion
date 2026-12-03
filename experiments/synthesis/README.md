# Synthesis: heuristic and GNN presentation draft

Open [the presentation entry point](../../presentation.html) for brief onboarding,
or go directly to [synthesis.html](../../synthesis.html). The synthesis compares current Momentum GNN and four controls at matched
forecast origins. It uses saved results only; the older GNN continuation appears
only as an explicitly historical reference link. Heuristic onboarding retains
its separate historical IC/LT experiment. All ten PNGs and their captions are in
[presentation-assets/](../../presentation-assets/).

Regenerate without training: `uv run python experiments/synthesis/build_presentation.py`.
The builder extracts six existing figures from the saved GNN report and plots
one historical heuristic figure, a full-week observed overview with separate
24-hour Momentum GNN forecast segments, and two current-model comparisons from the
embedded forecast curves and scores. The builder verifies core model source
fingerprints, metric coverage, common observed histories, and curve-derived
RMSE/endpoint errors before publishing. Rebuild the GNN report first if its
model code changes. Exported `wave_curves.csv` and `wave_selected.csv` provide
the plotted values and checkpoint choices alongside the metrics and manifest.

Interpretation caveats: IC restarts every observed adopter with fresh attempts;
the neural models allow external arrivals. At 84h the selected neural residual
is zero. The fixed recent-rate control differs from the moving, smoothed neural
base hazard. A win against that control alone cannot isolate learning, and
12-hour rankings do not necessarily hold at 24 hours.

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
