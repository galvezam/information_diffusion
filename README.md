# Higgs adoption prediction

This branch keeps the original **Independent Cascade (IC)** and **Linear Threshold
(LT)** implementations and replaces the previous learned-model experiments with
one small microscopic prediction experiment.

- [IC/LT baseline](experiments/heuristic/README.md): original code, notebook, report,
  and preserved numerical benchmark.
- [Microscopic GNN and MLP](experiments/gnn/README.md): next-hour user adoption
  probabilities, autonomous simulation, and cumulative adoption comparison.

## Run

Python 3.12+ and uv are required. Dependencies live in the project's `.venv`.

```sh
uv sync --locked
uv run python -m experiments.gnn.run
uv run python -m unittest experiments.gnn.test_gnn
```

The default experiment uses 5,000 users, one CPU thread, three sequential training
seeds, and 50 simulation runs per seed. It saves curves, scores, node predictions,
weights, and PNG/SVG figures to ignored `experiments/gnn/results/`.

The original baseline experiment remains available:

```sh
uv run python experiments/heuristic/run.py --export
```

Its original continuation scores use a different forecast initialization and
must not be ranked against the new experiment's scores. The new experiment
compares every model at the same hour-72 initialization.

## Data and layout

Place SNAP's compressed `higgs-social_network.edgelist.gz` and
`higgs-activity_time.txt.gz` in `data/` (already present in this working copy).
The original baseline report additionally reads `higgs-retweet_network.edgelist.gz`.
The observation window is July 1–7, 2012. Raw files, caches, environments, and
results are ignored by Git.

`diffusion/` holds shared topology-only sampling, first-retweet labels, and curve
scoring. `experiments/heuristic/` holds the unchanged baseline experiment.
`experiments/gnn/` holds the replacement learned experiment. `docs/` and the
progress PDF retain original project materials. Legacy GNN code, the mixed
notebook, and generated GNN/synthesis presentations remain available in the
original branch history; they are removed from this branch.
