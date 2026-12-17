# Higgs diffusion experiments

The [final report](final_paper/main.pdf) covers the original continuation,
matched-origin forecasts and the cascade notebook. The [class presentation](Diffusion%20Project%20Presentation%20Final.pptx)
uses the separate [microscopic experiments](experiments/microscopic/README.md).
Its hour-72 forecast restarts with 434 observed adopters. Protocol A instead
continues from the 47 observed before hour 24. These are distinct experiments.

Explore each experiment in its own folder. Reports embed their figures and can be
opened locally without installing anything.

For the initial presentation draft, open [presentation.html](presentation.html):
brief heuristic and GNN onboarding plus a cross-family synthesis. All ten PNG
figures and captions are in [presentation-assets/](presentation-assets/).
Rebuild from saved results (no training) with
`uv run python experiments/synthesis/build_presentation.py`.

- **[Heuristic models: IC and LT](experiments/heuristic/README.md)** — implemented.
  Open [heuristic_models.html](experiments/heuristic/heuristic_models.html) for the
  dataset, model mechanics, results, and limitations. A preserved
  [benchmark](experiments/heuristic/benchmark/README.md) holds the pre-GNN numbers.
- **[GNN](experiments/gnn/README.md)** — implemented. Open
  [gnn.html](experiments/gnn/gnn.html) for an animated event replay, momentum-aware
  forecasts, model comparisons, and downloadable presentation figures. From the
  project root, `open gnn.html` opens the report.
- **[Cascade analysis](cs4352_final_project.ipynb)** — includes an exploratory
  agent experiment with a hand-specified policy. Live calls are disabled by default.
- **[Synthesis](synthesis.html)** — initial heuristic/GNN comparison.

## Rebuild the final report

The tracked [cascade scores](results.json) supply Tables 5 and 6 and Figure 4.
The [continuation diagnostics](final_paper/continuation_diagnostics.csv) include
both pooled and within-hour AUC. The [presentation benchmark](experiments/microscopic/README.md)
keeps the restart and post-surge results separate from the continuation scores.

To rerun Protocol C from the repository root, use the project kernel. This step
downloads missing datasets, runs the simulations and training, and replaces the
notebook outputs and `results.json`. The Reddit and MemeTracker files in `data/`
must be the 120 MiB and 45 MiB prefixes used in the report.

```sh
uv sync --locked
uv run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 cs4352_final_project.ipynb
```

To use the saved results, start here. Install TeX with the `algorithms` package.
Put `aaai25.sty` and `aaai25.bst` from the [AAAI-25 author kit](https://aaai.org/authorkit25/)
in the TeX search path or in the local `.cache/report-tex/` directory.

```sh
uv run python final_paper/make_crossdataset_figure.py
export TEXINPUTS="$PWD/.cache/report-tex//:" BSTINPUTS="$PWD/.cache/report-tex//:"
cd final_paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

## Run the heuristic experiment

Python 3.12+ and [uv](https://docs.astral.sh/uv/) are required to regenerate results.
Run from the project root:

```sh
uv sync --locked
uv run python experiments/heuristic/run.py
```

This uses the project's virtual environment and rebuilds only
`experiments/heuristic/heuristic_models.html`. The original `uv run python run.py`
command remains a shortcut. The runner uses one process and one numerical-library
thread by default, with no GPU or API key. Unchanged graph samples reuse `.cache/`.

For PNGs, CSVs, simulation draws, and a reproducibility manifest:

```sh
uv run python experiments/heuristic/run.py --export
```

Exports go to ignored `experiments/heuristic/results/` and are overwritten by the
next export. The tracked `experiments/heuristic/benchmark/` snapshot is separate
and is never overwritten by the runner. The notebook keeps empty outputs; the
HTML is the rendered result. Select the root `.venv/bin/python` kernel to edit the
notebook interactively from the root or the experiment directory.

## Run the GNN experiment

```sh
uv sync --locked
uv run python experiments/gnn/run.py
uv run python experiments/gnn/run.py --export
uv run python -m unittest experiments.gnn.test_wave experiments.gnn.test_gnn
```

The default experiment uses one 5,000-user graph (seed 42) and forecasts from
hours 72, 84, 96, and 108, with 6/12/24-hour horizons. A momentum-aware GNN,
activity-only neural model, recent-rate persistence, IC, and LT start from the
same observed history at each origin. Fitting uses only pre-origin observations;
rollouts advance with simulated states. A separately labeled all-week
reconstruction demonstrates representation, not held-out forecasting skill.

The report embeds its animation, figures, PNG/SVG downloads, and presentation
ZIP without external runtime dependencies. `--export` additionally writes to
ignored `experiments/gnn/results/wave/`. Run the dependency-free replay logic
checks with `node experiments/gnn/test_replay.cjs` after building the report.

The separate [pre-burst report](experiments/gnn/preburst.html) preserves the
hour-24 continuation experiment and three-sample sensitivity check; rebuild it
with `uv run python experiments/gnn/run.py --preburst`. The original
[benchmark](experiments/gnn/benchmark/README.md) is never overwritten by the runner.
Both experiments use one CPU thread by default and leave source notebook outputs
empty. These are exploratory results from a previously inspected week.

## Shared code and data

```text
experiments/heuristic/       IC/LT notebook, models, tuning, runner, report, benchmark
experiments/gnn/             Original continuation and matched-origin forecasts
experiments/microscopic/     Presentation restart, log-count models and controls
experiments/prompted_agents/ Prompted-agent experiment
experiments/synthesis/       Cross-family comparison experiment
diffusion/data.py           Shared graph sampling and adoption labels
diffusion/evaluation.py     Shared curve scoring and reachability
data/                      Original compressed datasets (not tracked)
docs/                      Original proposal PDF and Word document
pyproject.toml + uv.lock    One reproducible virtual environment
```

Keep model-specific training, simulation, plots, and reports with their experiment.
Reuse `diffusion/` for model-independent functions. Experiments can import another
family's implementation when they need a control; avoid copying model code.

The aggregate forecasts share a sparse source-to-recipient graph, a fixed node
ordering, first-RT adoption labels, and simulation counts shaped
`(runs, hourly_boundaries)`. `diffusion.evaluation.evaluate_curves` scores the
ensemble mean against observed cumulative counts. The baseline initializes at
hour 24, fits boundaries 25–72, and tests boundaries 73–168 without injecting later
observations into the simulated state. The GNN wave demo instead refits and
reinitializes all families at matched later origins; its short-horizon errors
must not be ranked against the original week-long continuation errors. Future
comparisons must explicitly match sample, split, origin, and available information.

## Dataset setup

Download these three files from [SNAP](https://snap.stanford.edu/data/higgs-twitter.html)
into `data/`, keeping the `.gz` compression:

- `higgs-activity_time.txt.gz`
- `higgs-social_network.edgelist.gz`
- `higgs-retweet_network.edgelist.gz`

They are already present in this working copy. They cover July 1–7, **2012**;
2015 is the dataset update date. Raw data, environments, caches, and optional
exports are excluded from Git. Reports and compact benchmark snapshots are kept
with their experiments. Rebuilding each report is its end-to-end check.
