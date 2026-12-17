"""Positive control: can learned neighbor messages recover known synthetic diffusion?

This engineered process is a software/model check, never evidence about Higgs.
"""
import os
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
import torch

from diffusion.data import cumulative_counts
from diffusion.evaluation import evaluate_curves
from .investigate import CountFeatures, StandardizedModel, fit_standardized, observed_state_diagnostic
from .models import Features, rollout
from .hazard import HazardModel


def main():
    torch.set_num_threads(1)
    rng = np.random.default_rng(2026)
    n = 1000
    # Equal degree removes degree-based shortcuts; groups create local exposure.
    source, target = [], []
    for node in range(n):
        neighbors = [(node//20)*20+(node+i)%20 for i in (1,3,7)]
        source.extend(neighbors)
        target.extend([node]*3)
    graph = sparse.csr_matrix((np.ones(len(source)), (source,target)), shape=(n,n))
    history = np.full(n, np.inf)
    history[rng.choice(n, 20, replace=False)] = .5
    for hour in range(1,168):
        exposure = graph.T @ (history < hour).astype(float) / 3
        probability = .0005 + .04*exposure
        new = (history >= hour) & (rng.random(n) < probability)
        history[new] = hour+.5
    scores = []
    for variant, factory in (("logistic", StandardizedModel), ("hazard", HazardModel)):
        features = CountFeatures(graph) if variant == "logistic" else Features(graph)
        for name in ("MLP", "GNN", "GNN shuffled"):
            model, chosen, _ = fit_standardized(features, history, name, linear=True,
                                                model_factory=factory)
            curves, _ = rollout(model, features, history, 72, 168, 50)
            observed = cumulative_counts(history, np.arange(72,169))
            score = evaluate_curves({name:curves}, observed, np.arange(72,169), 72).iloc[0].to_dict()
            diagnostic, _ = observed_state_diagnostic(model, features, history, 72,168)
            scores.append(dict(score, **diagnostic, variant=variant, epoch=chosen["epoch"]))
    out = Path(__file__).resolve().parent/"results/investigation-synthetic"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(scores).to_csv(out/"metrics.csv", index=False)
    print(pd.DataFrame(scores).to_string(index=False))


if __name__ == "__main__":
    main()
