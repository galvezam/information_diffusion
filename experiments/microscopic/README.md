# Microscopic adoption → macroscopic diffusion

**Question:** Given the social graph and adoption history before hour h, which
inactive users will first retweet during [h, h+1)? Do actual neighbor connections
improve the resulting cumulative adoption forecast beyond a degree-aware MLP?

A node is a user; adoption is their first RT during the observed week. It is
permanent. Raw follower edges are reversed into information flow: A[u,v] means
u can influence v. The same topology-only 5,000-user sample is used by all models.

## Three small learned models

Every user has six input features: adopted status, adoption in the previous hour,
standardized log in/out degree, population adopted fraction, and population
new-adopter fraction in the previous hour. All dynamic features use history
strictly before h. Static degrees use the available social graph.

- **MLP:** six inputs → 16 ReLU units → one sigmoid adoption probability.
- **GNN:** average the four user-specific features of incoming neighbors,
  concatenate these four messages with the six own features, then apply
  10 → 16 ReLU → one sigmoid. This is a single directed mean-aggregation layer.
- **GNN shuffled:** identical to GNN, but a fixed permutation shuffles message
  source identities before aggregation. It has identical parameter count and
  tests whether the actual alignment between users and connections matters.

The MLP has no neighbor messages but retains user degrees. Thus the comparison
isolates neighbor information beyond degree, rather than all topology. The
shuffled control preserves each recipient's number of inputs but is not a
full degree-preserving graph rewiring. Sparse input aggregation is precomputed
for training; for this one-layer architecture it is mathematically equivalent
to computing it inside every forward pass. There are no embeddings, residual
rate corrections, attention layers, or post-training calibration.

## Training and evaluation

1. Build one binary example for each inactive user at each hour from 24 to 71.
   The target is first adoption in that next hour. Already adopted users are
   excluded from the loss; their states remain available to neighbors.
2. Use hours 24–59 for fitting and 60–71 for chronological validation. Select
   0, 10, 25, 50, or 100 epochs by validation binary cross-entropy. Reinitialize
   and refit for that many epochs on all hours 24–71. Optimize unweighted binary
   cross-entropy with Adam (learning rate .01, weight decay .0001). Initialize
   the output bias from smoothed training-only prevalence. No class balancing
   is used, so predicted probabilities retain their frequency interpretation.
3. Fit IC/LT parameters and step durations against the observed pre-origin
   cumulative curve from hour 24 through 72, using their existing grid and
   unchanged simulator. Reinitialize all models with the observed adopters
   strictly before hour 72. IC gives those seeds one fresh attempt; LT draws
   fresh thresholds. These are explicit snapshot approximations.
4. Forecast hours 72–167 autonomously. At each hour, sample each inactive user's
   adoption from its predicted probability. Update all users synchronously;
   then use only simulated states in the next step. No future observed states
   or population activity enter the rollout.
5. Count adopted users at each boundary, average across simulations, and compare
   to the observed cumulative curve at boundaries 73–168. **Cumulative-curve
   RMSE is primary**; MAE and signed final-count error are secondary. The
   initialization boundary is excluded from scoring. Never sum repeated hourly
   probabilities for the same user: each simulated user can adopt only once.

Three sequential seeds (42, 43, 44) each use 50 simulation runs. Parameters and
checkpoints are never selected on forecast errors. `gains.csv` reports paired
MLP-minus-GNN and shuffled-minus-GNN RMSE: positive means the GNN improved the
curve. `aggregate_metrics.csv` scores the pooled ensemble; `metrics.csv` scores
each replicate separately. Pooling and averaging replicate RMSE are different.

This is an exploratory comparison on one previously inspected week and one
nonrepresentative graph sample. Random-seed variation does **not** establish
statistical significance. Evidence for graph contribution would be consistent
positive gains against both controls, followed by testing on additional graph
samples and independent events. Curve accuracy alone cannot prove correct user
identities or causal influence. IC/LT cannot activate users disconnected from
seeds; neural models can represent adoption from outside the sampled network.

## Run and inspect

From the repository root:

```sh
uv sync --locked
uv run python -m experiments.microscopic.run
uv run python -m unittest experiments.microscopic.test_gnn
```

Use `--seeds 42 --runs 10 --fit-runs 3` for a shorter run. Use `--graph-seed 7`
and a separate `--output` directory for topology-sample sensitivity. All runs
use one numerical thread and one process. The original baseline files are never
rewritten by this experiment.

Outputs in ignored `experiments/microscopic/results/`:

- `cumulative_adoption.png` / `.svg`: observed and predicted cumulative curves.
  Shading is simulation 10–90% spread, not a confidence interval.
- `curves.csv`, `metrics.csv`, `aggregate_metrics.csv`, `gains.csv`: curve scores.
- `node_predictions.csv`: per-user adoption probabilities derived from autonomous
  rollouts at 24 hours and the final horizon, with observed outcomes for inspection.
- `adoption_times.npz`, `draws.npz`, `nodes.csv`: individual sampled histories,
  cumulative counts, and node ordering; infinity means no simulated adoption.
- `selected.csv`, `training.csv`, `baseline_selected.csv`, `baseline_search.csv`:
  selection records; `weights.pt`: fitted weights.
- `manifest.json`: settings, input/source fingerprints, features, and limitations.

Code: `models.py` defines features, models, and simulation; `training.py` handles
binary labels and fitting; `experiment.py` compares models; `run.py` exports results.

## Initial default run

The pooled cumulative-curve RMSE was 1,585.8 users for GNN, 1,591.4 for MLP,
1,594.1 for shuffled GNN, 754.7 for IC, and 427.1 for LT. The GNN's improvement
over MLP is only about 0.35%; its gain against the shuffled control changes sign
across seeds. This run provides little evidence that real neighbor messages add
useful forecasting information. All three learned models substantially miss
the post-training surge. The follow-up below uses this already examined week
for exploratory design work, not independent confirmation.

## Follow-up: model design versus data limitations

The investigation ran 64 Higgs model fits plus six synthetic controls. It kept
the original failure and all unsuccessful candidates. IC/LT code remains unchanged.
View [model comparisons](results/investigation-report/model_comparison.png) and
[the data shift / synthetic check](results/investigation-report/data_and_positive_control.png).

`investigate.py` tests six formulations: original, optimization-only (raw inputs,
longer training and no weight decay), standardized inputs, log-count inputs,
logistic regression on log-count inputs, and an additive neural adoption-rate
model. The log-count GNN keeps the same one-hop, 16-hidden-unit architecture;
it expresses recent population activity and incoming adoption exposure as
`log1p(count)` instead of tiny fractions, then standardizes using fitting data
only. The MLP receives the corresponding non-neighbor features. All neural
variants still learn individual next-hour adoption labels.

Revised training uses Adam at .01, unweighted BCE divided by training prevalence
(a constant scaling, not class reweighting), no weight decay, and checkpoints
0/25/100/300. Normalizers and models are refitted using pre-origin data only.
Selection can use validation BCE or autonomous cumulative-curve RMSE over the
last 12 pre-origin hours, with 20 common-random-number simulations per checkpoint.
Reported forecast scores never select checkpoints.

The `hazard.py` alternative learns a background rate from fixed user degrees plus
nonnegative contributions from mean incoming active/recent fractions. It maps
the sum to probability with `1 - exp(-rate)`, avoiding exponential extrapolation
of cumulative population activity. This deliberately simple rate formulation
is an experimental control, not a new default declared superior on real data.

Findings:

- **Design mattered, but simply training harder did not fix the original task.**
  Standardization often improved pre-origin likelihood but created unstable
  autonomous feedback. The optimization-only control also failed to beat LT.
  The additive GNN reduced the hour-72 long-forecast RMSE to about 1,107, still
  far above LT's approximately 424 in that run; validation selected epoch zero,
  so this is an initialization/inductive-prior result, not learned graph skill.
- **Comparable forecasts are possible after the surge.** At origin 96, the
  log-count variant with curve-based validation was frozen and evaluated on
  graph seeds 42/7/21 and training seeds 42/43/44. Across those nine cases, mean
  per-case cumulative RMSE was MLP 62.0, GNN 80.1, shuffled GNN 90.3, recent rate
  84.8, IC 325.5, and LT 1,422.8. These are 24-hour forecasts, not a replacement
  score for the original 96-hour task. The GNN beat MLP in only 2/9 cases.
  Pooling the three training-seed ensembles before scoring also leaves the MLP
  ahead on all three graph samples. The seed-42 GNN ensemble scores 73.6 versus
  MLP 67.9 and recent rate 51.5. Mean replicate RMSE and pooled-curve RMSE are
  separately exported; they must not be conflated.
- **The original cutoff precedes a new regime.** The default graph provides
  only 387 positive training user-hours. The largest training-hour count is 23;
  the later peak is 335. The dataset surrounds the July 4 announcement, per
  [SNAP's dataset description](https://snap.stanford.edu/data/higgs-twitter.html).
  Our models receive no announcement or external-news covariate. This is one
  observed event, not a collection of independent waves from which to learn
  when such shocks happen. This limits what the experiment establishes; it is
  not a proof that all possible forecasting methods must fail.
- **Much of the influencing context is omitted.** The default induced sample
  retains 40.7% of its users' incoming social edges; 47.2% of sampled adopters'
  first-retweet targets are outside the sample. For graph seeds 7 and 21, the
  outside-target fractions are 84.2% and 71.3%. Source location is descriptive
  evidence of missing context, not a causal attribution for each adoption.
- **The learning pipeline can recover real graph signal when it is present.**
  In a synthetic, known neighbor-driven process with equal-degree users, the
  additive-rate GNN scores RMSE 10.2 versus MLP 117.2 and shuffled GNN 92.4.
  Its mean within-hour AUC is .828 versus .500 for MLP. This is a positive
  software/model control, not evidence of the same mechanism in Higgs.

Use the revised MLP/GNN comparison as a short-horizon forecasting experiment
with an explicit negative/weak graph-contribution finding. Retain the original
pre-surge forecast as a stress test. Establishing a general graph advantage
would require independent events/cascades and more complete exposure histories.
The samples and seeds here do not supply independent-event statistical evidence.

Reproduce the investigation from the repository root (all jobs are sequential
and single-threaded; separate invocations may be run sequentially):

```sh
uv run python -m experiments.microscopic.investigate --variants original standardized log-count logistic --models MLP GNN --output experiments/microscopic/results/investigation-sweep
uv run python -m experiments.microscopic.investigate --variants optimized --models MLP GNN --output experiments/microscopic/results/investigation-optimize
uv run python -m experiments.microscopic.investigate --variants original log-count logistic --models MLP GNN --origins 72 84 96 120 --horizon 24 --selection curve --runs 30 --output experiments/microscopic/results/investigation-rolling
uv run python -m experiments.microscopic.investigate --variants hazard --selection curve --runs 30 --output experiments/microscopic/results/investigation-hazard
uv run python -m experiments.microscopic.investigate --variants log-count --origins 96 --horizon 24 --graph-seeds 42 7 21 --seeds 42 43 44 --selection curve --runs 30 --output experiments/microscopic/results/investigation-sensitivity
uv run python -m experiments.microscopic.investigate --audit-coverage --graph-seeds 42 7 21 --output experiments/microscopic/results/investigation-sweep
uv run python -m experiments.microscopic.synthetic_check
uv run python -m experiments.microscopic.report_investigation
uv run python -m unittest experiments.microscopic.test_gnn experiments.microscopic.test_investigate
```

Each investigation directory saves every candidate's scores, selection history,
curves, and autonomous per-user adoption probabilities. `observed_state_*` files
are explicitly teacher-forced next-hour diagnostics, not autonomous forecast
scores. `investigation-report/` contains figures, paired gains, summary JSON,
mean replicate scores, and pooled ensemble scores. All generated results remain
ignored; the experiment code and these instructions are the reproducible source.
