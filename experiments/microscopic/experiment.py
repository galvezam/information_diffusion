"""Matched-origin comparison; cumulative adoption RMSE is the primary metric."""
import numpy as np
import pandas as pd

from diffusion.data import cumulative_counts
from diffusion.evaluation import evaluate_curves
from experiments.heuristic.experiment import PARAMETERS
from experiments.heuristic.models import ensemble
from .models import Features, MODEL_NAMES, rollout
from .training import fit


def fit_baselines(graph, history, start, origin, fit_runs=10, seed=42):
    """Fit the original IC/LT parameters and step durations on pre-origin data."""
    boundaries = np.arange(start + 1, origin + 1)
    observed = cumulative_counts(history, boundaries)
    rows = []
    for name, parameters in PARAMETERS.items():
        for step_hours in (1, 3, 6, 12):
            for parameter in parameters:
                curves = ensemble(graph, history < start, boundaries - start,
                                  name, parameter, step_hours, fit_runs, seed)
                rows.append(dict(model=name, parameter=parameter, step_hours=step_hours,
                                 fit_rmse=float(np.sqrt(np.mean((curves.mean(0) - observed) ** 2)))))
    search = pd.DataFrame(rows)
    best = search.loc[search.groupby("model").fit_rmse.idxmin()].reset_index(drop=True)
    return best, search


def run_experiment(graph, history, start=24, origin=72, end=168,
                   runs=50, fit_runs=10, seeds=(42, 43, 44),
                   validation_hours=12, checkpoints=(0, 10, 25, 50, 100)):
    if not 0 <= start < origin < end or runs < 1 or fit_runs < 1 or not seeds:
        raise ValueError("Require ordered boundaries, positive runs, and seeds")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Replicate seeds must be distinct")
    history = np.asarray(history, dtype=float)
    if history.shape != (graph.shape[0],) or np.isnan(history).any():
        raise ValueError("One adoption timestamp (or infinity) is required per node")
    features = Features(graph)
    past = np.where(history < origin, history, np.inf)
    best, search = fit_baselines(graph, past, start, origin, fit_runs, seeds[0])
    hours = np.arange(origin, end + 1)
    observed = cumulative_counts(history, hours)
    predictions = {name: [] for name in (*MODEL_NAMES, "IC", "LT", "No growth")}
    metrics, selections, training, microscopic, histories, weights = [], [], [], [], {}, {}
    for seed in seeds:
        print(f"Replicate {seed}: fitting microscopic models", flush=True)
        replicate = {}
        for name in MODEL_NAMES:
            model, selected, log = fit(features, past, name, start, origin,
                                       validation_hours, checkpoints, seed)
            curves, times = rollout(model, features, past, origin, end, runs, seed + 10000)
            replicate[name] = curves
            selections.append(selected)
            training.append(log)
            histories[f"{name}_{seed}"] = times
            weights[f"{name}_{seed}"] = model.state_dict()
            # Marginals derive from autonomous trajectories, not refreshed test states.
            for horizon in sorted({min(24, end-origin), end-origin}):
                risk = past == np.inf
                p = (times < origin + horizon).mean(0)
                y = history < origin + horizon
                microscopic.append(pd.DataFrame(dict(model=name, seed=seed,
                    boundary=origin+horizon, node_index=np.flatnonzero(risk),
                    probability=p[risk], adopted=y[risk].astype(int))))
        for row in best.itertuples():
            # Same observed origin for all models. IC gives existing adopters one
            # fresh attempt; LT draws new fixed thresholds (snapshot approximation).
            replicate[row.model] = ensemble(graph, past < origin, hours-origin,
                row.model, row.parameter, row.step_hours, runs, seed+10000)
        replicate["No growth"] = np.full((runs, len(hours)), observed[0])
        scores = evaluate_curves(replicate, observed, hours, origin)
        scores["seed"] = seed
        metrics.append(scores)
        for name, curves in replicate.items():
            predictions[name].append(curves)
    predictions = {name: np.concatenate(values) for name, values in predictions.items()}
    metrics = pd.concat(metrics, ignore_index=True)
    # Positive gain means the actual GNN has lower cumulative-curve RMSE.
    pivot = metrics.pivot(index="seed", columns="model", values="test_rmse")
    gains = pd.DataFrame({"seed": pivot.index,
        "mlp_minus_gnn_rmse": (pivot["MLP"]-pivot["GNN"]).to_numpy(),
        "shuffled_minus_gnn_rmse": (pivot["GNN shuffled"]-pivot["GNN"]).to_numpy()})
    return dict(hours=hours, observed=observed, predictions=predictions,
                metrics=metrics, aggregate_metrics=evaluate_curves(predictions, observed, hours, origin),
                gains=gains, selected=pd.DataFrame(selections), training=pd.concat(training),
                baseline_selected=best, baseline_search=search,
                microscopic=pd.concat(microscopic, ignore_index=True),
                histories=histories, weights=weights)
