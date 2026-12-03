"""Keep fitting labels separate from autonomous simulation and later scoring."""
import numpy as np
import pandas as pd
import torch

from diffusion.data import cumulative_counts
from diffusion.evaluation import evaluate_curves
from .models import Features, MODEL_NAMES, ensemble
from .training import fit_model, one_step


def run_experiment(graph, first_hours, seed_hour=24, train_end=48, validation_end=60,
                   fit_end=72, end_hour=168, runs=50, random_seed=42, epochs=100):
    if not 0 < seed_hour < train_end < validation_end < fit_end < end_hour:
        raise ValueError("Require origin < train_end < validation_end < fit_end < end_hour")
    first_hours = np.asarray(first_hours, dtype=float)
    if first_hours.shape != (graph.shape[0],) or np.isnan(first_hours).any() or np.any(first_hours < 0):
        raise ValueError("Expected nonnegative first-hour labels (infinity for non-adopters)")
    if runs < 1:
        raise ValueError("runs must be positive")
    torch.set_num_threads(1)
    features = Features(graph, seed_hour, fit_end)
    hours = np.arange(seed_hour, end_hour + 1)
    seeds = first_hours < seed_hour
    # Censor future timestamps before passing anything to the fitting routine.
    early = np.where(first_hours < fit_end, first_hours, np.inf)
    predictions, models, choices, tuning, history = {}, {}, [], [], []
    scores, calibration, pr_curves, hourly = [], [], [], []
    for name in MODEL_NAMES:
        model, chosen, search, trace = fit_model(features, early, name, train_end,
            validation_end, epochs=epochs, seed=random_seed)
        models[name] = model
        choices.append(chosen)
        tuning.append(search)
        history.append(trace)
        predictions[name] = ensemble(model, features, seeds, end_hour, runs, random_seed + 10000)
        for split, boundaries in (("Calibration (in-sample)", range(validation_end, fit_end)),
                                  ("Test (observed states)", range(fit_end, end_hour))):
            metrics, bins, pr, per_hour = one_step(model, features, first_hours, boundaries)
            scores.append(dict(split=split, **metrics))
            calibration.append(bins.assign(model=name, split=split))
            pr_curves.append(pr.assign(model=name, split=split))
            hourly.append(per_hour.assign(split=split))
    observed = cumulative_counts(first_hours, hours)
    predictions["No growth"] = np.full((1, len(hours)), seeds.sum())
    rate = (observed[hours == fit_end][0] - observed[0]) / (fit_end - seed_hour)
    predictions["Linear trend"] = np.minimum(len(seeds), observed[0] + rate * (hours - seed_hour))[None, :]
    return dict(hours=hours, observed=observed, seeds=seeds, predictions=predictions,
                models=models, features=features, best=pd.DataFrame(choices),
                tuning=pd.concat(tuning, ignore_index=True), history=pd.concat(history, ignore_index=True),
                metrics=evaluate_curves(predictions, observed, hours, fit_end),
                one_step=pd.DataFrame(scores), calibration=pd.concat(calibration, ignore_index=True),
                pr_curves=pd.concat(pr_curves, ignore_index=True), hourly=pd.concat(hourly, ignore_index=True))
