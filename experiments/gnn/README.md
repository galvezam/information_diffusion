# Higgs diffusion: event replay and short forecasts

Open **[gnn.html](gnn.html)** for the offline report. It explains the data,
assumptions, feature schema, model mechanics, and results for a first-time reader.
The animation replays observed adoption and precomputed forecasts; each figure
has PNG/SVG download links, and a presentation ZIP bundles figures and captions.

From the repository root:

```sh
open gnn.html
uv sync --locked
uv run python experiments/gnn/run.py --export
uv run python -m unittest experiments.gnn.test_wave experiments.gnn.test_gnn
node experiments/gnn/test_replay.cjs
```

From this folder, use `uv run python run.py --export`. No GPU, API key, notebook
server, or external JavaScript service is needed. Training uses one process and
one numerical thread by default. Python dependencies stay in the root virtual
environment, managed by uv. The replay logic check uses Node with no packages;
it exercises a small DOM stub, not a real browser or PNG renderer.

## Experiment

A topology-only 5,000-user graph sample (seed 42) supplies directed influence
edges. Adoption is the actor's first RT in the week. Each forecast starts from
observations strictly before its origin: **72, 84, 96, or 108 hours** after July 1,
2012, UTC. The same 50-draw simulations are scored over 6-, 12-, and 24-hour horizons.

The models are recent-rate persistence, an activity-only neural model, a
momentum-aware mean-aggregation GNN, and refitted/reinitialized IC and LT. The
neural models receive counts and growth ratios over the last 1, 3, and 6 hours;
the GNN additionally sees user degree and incoming-neighbor activity/recency.
During forecasts those features advance using simulated adoptions only.

Select neural checkpoints using the last six pre-origin hours, then refit for
that epoch count on all pre-origin training examples. A separate all-week fit
with observed-state refresh is labeled **retrospective reconstruction**, never
scored as a held-out forecast. The report includes exact settings and fingerprints.

At origin 96, GNN 12-hour cumulative RMSE is about 25.7 users versus 39.1 for
recent-rate persistence and 23.6 for activity-only learning. At origin 84 the
neural models select epoch zero and coincide with a moving recent-rate hazard.
The graph does not consistently beat crowd-level activity. Origin 72 remains a
hard unseen-surge test; later origins also cover easier parts of the wave.

## Where to work

- `analysis.ipynb`: settings, first-reader narrative, and report composition.
- `momentum.py`: schema v2, sparse messages, neural fitting, state updates.
- `wave.py`: matched-origin experiment, heuristic fitting, metrics, manifests.
- `presentation.py`: static figures, presentation kit, layout, replay payload.
- `replay.js`, `report.css`: self-contained player and report styling.
- `run.py`: execute the notebook in memory and render HTML.
- `test_wave.py`, `test_gnn.py`: temporal boundaries, leakage, direction, metrics.
- `test_replay.cjs`: playback/control/export-handler regression checks.

The notebook keeps empty outputs on disk. Select the root `.venv/bin/python`
kernel when editing interactively. `run.py` discovers the shared root and works
from either the repository root or this folder.

## Exports and presentation assets

Normal runs rebuild `gnn.html`, including its embedded figure downloads and ZIP.
`--export` also writes ignored `results/wave/`:

- `figures/`: six figures in 200-dpi PNG and editable SVG formats.
- `presentation-kit.zip`, `captions.txt`: slide-ready assets and explanations.
- `metrics.csv`, `curves.csv`: all origins, horizons, and models.
- `selected.csv`, `search.csv`: checkpoint and heuristic parameter selection.
- `local_scores.csv`, `local_curves.csv`: separately labeled observed-state scores.
- `reconstruction.csv`: all-week in-sample reconstruction only.
- `feature_schema.json`, `feature_examples.csv`: exact feature contract and examples.
- `replay_data.json`: observed and simulated data used by the player.
- `sample_nodes.csv`, `weights.pt`, `draws.npz`, `manifest.json`: replay/provenance.

The player downloads the selected frame as SVG or a 2200 × 1300 PNG. It depicts
160 topology-selected users with fixed layout; curves and metrics use all 5,000.
Displayed edges are simplified undirected routes for readability, not inferred
transmissions. IC/LT have aggregate curves but no per-node animation trace.

## Separate continuation reference

[preburst.html](preburst.html), `preburst.ipynb`, and the preserved
[benchmark/](benchmark/README.md) retain the hour-24 continuation experiment.
Its implementation remains in `models.py`, `training.py`, `experiment.py`, and
`artifacts.py`. Rebuild it with:

```sh
uv run python experiments/gnn/run.py --preburst --export
```

That export still uses `results/` and its `sample-7/` / `sample-21/` folders; the
wave demo uses the separate `results/wave/` directory. The runner never writes
into `benchmark/`. Do not compare the continuation benchmark's RMSE directly
with a later-origin 12-hour forecast. The original heuristic report and snapshot
remain unchanged.

[All experiments](../../README.md)
