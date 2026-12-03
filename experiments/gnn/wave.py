"""Forecast the next part of an adoption wave from matched observed origins."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from diffusion.data import cumulative_counts
from experiments.heuristic.experiment import PARAMETERS
from experiments.heuristic.models import ensemble as heuristic_ensemble
from .artifacts import sha256
from .momentum import (LEARNED, SCHEMA, MomentumFeatures, fit_momentum, fit_reconstruction,
                       observed_state_predictions, rollout)
from .training import classification_metrics

MODELS = ("Recent rate", "Activity only", "Momentum GNN", "IC", "LT")
DEFAULTS = dict(origins=[72, 84, 96, 108], horizons=[6, 12, 24], runs=50,
                fit_runs=10, random_seed=42, start=24, end=168,
                checkpoints=[0, 8, 16, 32, 64], validation_hours=6, reconstruction_epochs=128)


def fit_heuristic(graph, first_hours, origin, name, horizon, runs, fit_runs, seed):
    """Fit the previous 24-hour curve, then reinitialize at the common origin."""
    start = origin - 24
    elapsed = np.arange(1, 25)
    target = cumulative_counts(first_hours, start + elapsed)
    rows = []
    for parameter in PARAMETERS[name]:
        for duration in (1, 3, 6, 12):
            draws = heuristic_ensemble(graph, first_hours < start, elapsed, name,
                                       parameter, duration, fit_runs, seed)
            rows.append(dict(origin=origin, model=name, parameter=parameter, step_hours=duration,
                fit_rmse=float(np.sqrt(np.mean((draws.mean(0) - target) ** 2)))))
    chosen = min(rows, key=lambda row: row["fit_rmse"])
    draws = heuristic_ensemble(graph, first_hours < origin, np.arange(horizon + 1), name,
                                chosen["parameter"], chosen["step_hours"], runs, seed + 10000)
    return draws, chosen, pd.DataFrame(rows)


def forecast_metrics(predictions, observed, origin, horizons):
    rows = []
    for name, draws in predictions.items():
        mean = draws.mean(0)
        for horizon in horizons:
            error = mean[1:horizon+1] - observed[1:horizon+1]
            rate_error = np.diff(mean[:horizon+1]) - np.diff(observed[:horizon+1])
            rows.append(dict(origin=origin, horizon=horizon, model=name,
                cumulative_rmse=float(np.sqrt(np.mean(error ** 2))),
                cumulative_mae=float(np.abs(error).mean()),
                hourly_rmse=float(np.sqrt(np.mean(rate_error ** 2))),
                hourly_mae=float(np.abs(rate_error).mean()),
                observed_new=int(observed[horizon] - observed[0]),
                predicted_new=float(mean[horizon] - mean[0]),
                final_error=float(mean[horizon] - observed[horizon])))
    return pd.DataFrame(rows)


def run_wave_experiment(graph, first_hours, config=None, progress=print):
    config = dict(DEFAULTS, **(config or {}))
    first_hours = np.asarray(first_hours, dtype=float)
    origins, horizons = config["origins"], config["horizons"]
    if not origins or not horizons or min(horizons) < 1 or len(set(origins)) != len(origins):
        raise ValueError("Require distinct origins and positive horizons")
    if min(origins) <= config["start"] + config["validation_hours"] or max(origins) + max(horizons) > config["end"]:
        raise ValueError("Origins must leave room for training, validation, and the full forecast")
    if first_hours.shape != (graph.shape[0],) or np.isnan(first_hours).any() or np.any(first_hours < 0):
        raise ValueError("Invalid adoption labels")
    torch.set_num_threads(1)
    features = MomentumFeatures(graph)
    forecasts, metrics, choices, searches, local_scores, local_curves = {}, [], [], [], [], []
    models = {}
    for origin in origins:
        started = time.perf_counter()
        early = np.where(first_hours < origin, first_hours, np.inf)
        predictions, traces = {}, {}
        predictions["Recent rate"], traces["Recent rate"] = rollout(features, early, origin,
            max(horizons), config["runs"], seed=config["random_seed"] + 10000)
        for name in LEARNED:
            model, selected, search = fit_momentum(features, early, origin, name,
                start=config["start"], validation_hours=config["validation_hours"],
                checkpoints=tuple(config["checkpoints"]), seed=config["random_seed"])
            models[(origin, name)] = model
            choices.append(selected)
            searches.append(search)
            predictions[name], traces[name] = rollout(features, early, origin, max(horizons),
                config["runs"], model, config["random_seed"] + 10000)
            series, y, p = observed_state_predictions(model, features, first_hours,
                                                     range(origin, origin + max(horizons)))
            if len(y):
                score, _ = classification_metrics(y, p)
                local_scores.append(dict(origin=origin, model=name, **score))
            local_curves.append(series.assign(origin=origin, model=name))
        for name in ("IC", "LT"):
            predictions[name], selected, search = fit_heuristic(graph, early, origin, name,
                max(horizons), config["runs"], config["fit_runs"], config["random_seed"])
            choices.append(selected)
            searches.append(search)
        hours = np.arange(origin, origin + max(horizons) + 1)
        observed = cumulative_counts(first_hours, hours)
        metrics.append(forecast_metrics(predictions, observed, origin, horizons))
        forecasts[origin] = dict(hours=hours, observed=observed, predictions=predictions,
                                  traces=traces, seconds=time.perf_counter()-started)
        if progress:
            progress(f"Origin {origin}: fit and {max(horizons)}h rollout complete ({forecasts[origin]['seconds']:.1f}s)", flush=True)
    # A clearly separate representation demo: all-week fitted, observed-state inputs.
    reconstruction = []
    for name in LEARNED:
        model, selected = fit_reconstruction(features, first_hours, name,
            start=config["start"], end=config["end"], epochs=config["reconstruction_epochs"],
            seed=config["random_seed"])
        models[(config["end"], name)] = model
        selected["purpose"] = "retrospective reconstruction"
        choices.append(selected)
        series, _, _ = observed_state_predictions(model, features, first_hours,
                                                 range(config["start"], config["end"]))
        reconstruction.append(series.assign(model=name))
    if progress:
        progress("Retrospective observed-state reconstruction complete", flush=True)
    return dict(config=config, features=features, forecasts=forecasts, models=models,
        metrics=pd.concat(metrics, ignore_index=True), selected=pd.DataFrame(choices),
        search=pd.concat(searches, ignore_index=True), local_scores=pd.DataFrame(local_scores),
        local_curves=pd.concat(local_curves, ignore_index=True),
        reconstruction=pd.concat(reconstruction, ignore_index=True))


def curve_table(result):
    rows = []
    for origin, forecast in result["forecasts"].items():
        for name, draws in forecast["predictions"].items():
            for i, hour in enumerate(forecast["hours"]):
                rows.append(dict(origin=origin, hour=int(hour), lead=i, model=name,
                    observed=int(forecast["observed"][i]), mean=float(draws[:, i].mean()),
                    p10=float(np.quantile(draws[:, i], .1)), p90=float(np.quantile(draws[:, i], .9)),
                    observed_new=float(forecast["observed"][i]-forecast["observed"][i-1]) if i else np.nan,
                    predicted_new=float((draws[:, i]-draws[:, i-1]).mean()) if i else np.nan))
    return pd.DataFrame(rows)


def make_manifest(root, result, graph_info, node_ids):
    root = Path(root)
    sources = ["diffusion/data.py", "experiments/heuristic/models.py", "experiments/heuristic/experiment.py",
               "experiments/gnn/analysis.ipynb", "pyproject.toml", "uv.lock"]
    sources += [str(p.relative_to(root)) for p in sorted((root / "experiments/gnn").iterdir())
                if p.suffix in (".py", ".js", ".css", ".cjs")]
    return dict(config=result["config"], n_nodes=len(node_ids), schema=SCHEMA,
        graph={k: v for k, v in graph_info.items() if k != "signature"},
        node_order_sha256=hashlib.sha256(np.asarray(node_ids, dtype="<i4").tobytes()).hexdigest(),
        input_sha256={p.name: sha256(p) for p in sorted((root / "data").glob("*.gz"))},
        source_sha256={p: sha256(root / p) for p in sources},
        packages={p: importlib.metadata.version(p) for p in ("numpy", "scipy", "pandas", "torch", "matplotlib", "networkx")},
        protocol=dict(forecast="fit strictly before each origin; reinitialize from observed history; no future refresh",
            selection="last 6 pre-origin hours; select epoch by NLL; refit that epoch count on all pre-origin data",
            heuristics="fit previous 24h cumulative curve; reinitialize at forecast origin; IC seeds get fresh attempts",
            reconstruction="fit through hour 168 and refresh observed states hourly; not a held-out forecast",
            simulation="50 seeded CPU draws by default; percentile bands reflect simulation noise only",
            scope="exploratory single-week classroom demonstration; overlapping horizons are not independent replicates"))


def export_wave(folder, result, manifest, node_ids, first_hours):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for key in ("metrics", "selected", "search", "local_scores", "local_curves", "reconstruction"):
        result[key].to_csv(folder / f"{key}.csv", index=False)
    curve_table(result).to_csv(folder / "curves.csv", index=False)
    pd.DataFrame(dict(node_id=node_ids, first_rt_hour=first_hours)).to_csv(folder / "sample_nodes.csv", index=False)
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (folder / "feature_schema.json").write_text(json.dumps(SCHEMA, indent=2) + "\n")
    np.savez_compressed(folder / "draws.npz", **{f"h{origin}_{name.replace(' ', '_')}": draws
        for origin, forecast in result["forecasts"].items() for name, draws in forecast["predictions"].items()})
    torch.save({f"h{origin}_{name}": model.state_dict() for (origin, name), model in result["models"].items()}, folder / "weights.pt")
    rows = []
    for origin in result["config"]["origins"]:
        x, offset, risk = result["features"].build(first_hours, origin, "Momentum GNN")
        names = SCHEMA["global_features"] + SCHEMA["node_features"] + SCHEMA["incoming_mean_features"]
        for i in np.flatnonzero(risk[0])[:10]:
            rows.append(dict(origin=origin, node_id=int(node_ids[i]), base_logit=float(offset[0]),
                             **dict(zip(names, x[0, i].astype(float)))))
    pd.DataFrame(rows).to_csv(folder / "feature_examples.csv", index=False)
