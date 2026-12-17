"""Controlled exploratory ablations; no test labels enter feature fitting or selection.

Run: uv run python -m experiments.microscopic.investigate --help
All scenarios and failed candidates are exported, not only the best test score.
"""
import os
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
import torch
from torch import nn
from torch.nn import functional as F

from diffusion.data import load_activity, sample_social, first_retweet_hours, cumulative_counts
from diffusion.evaluation import evaluate_curves
from experiments.heuristic.models import ensemble
from .experiment import fit_baselines
from .models import Features, rollout
from .training import examples, fit as original_fit
from .hazard import HazardModel

ROOT = Path(__file__).resolve().parents[2]


class CountFeatures(Features):
    """Same one-hop mean messages, expressed as log counts instead of tiny fractions.

    Six own features are unchanged except population new-adopter fraction becomes
    log1p(previous-hour new adopters). Two dynamic messages become log1p(incoming
    adopted/new counts). Own degree and mean neighbor degree remain available.
    """
    def __init__(self, graph, shuffle_seed=2026):
        super().__init__(graph, shuffle_seed)
        self.degree = np.asarray(graph.sum(axis=0)).ravel()

    def inputs(self, history, hour, name):
        x = super().inputs(history, hour, name)
        x[:, :, 5] = np.log1p(x[:, :, 5] * self.n_nodes)
        if name != "MLP":
            x[:, :, 6:8] = np.log1p(x[:, :, 6:8] * self.degree[None, :, None])
        return x


class StandardizedModel(nn.Module):
    def __init__(self, name, x, rate, linear=False):
        super().__init__()
        self.name = name
        mean, scale = x.mean(0), x.std(0, correction=0)
        # Constant columns carry no evidence; don't amplify numerical noise.
        scale = torch.where(scale > 1e-5, scale, torch.ones_like(scale))
        self.register_buffer("mean", mean)
        self.register_buffer("scale", scale)
        self.network = (nn.Linear(x.shape[1], 1) if linear else
                        nn.Sequential(nn.Linear(x.shape[1], 16), nn.ReLU(), nn.Linear(16, 1)))
        last = self.network if linear else self.network[-1]
        nn.init.zeros_(last.weight)
        nn.init.constant_(last.bias, float(np.log(rate / (1-rate))))

    def forward(self, x):
        return self.network((x - self.mean) / self.scale).squeeze(-1)


class UnscaledModel(StandardizedModel):
    """Optimization-only control: same training as standardized, raw inputs."""
    def __init__(self, name, x, rate, linear=False):
        super().__init__(name, x, rate, linear)
        self.mean.zero_()
        self.scale.fill_(1)


def ranking_metrics(y, p):
    """Tie-correct ROC AUC and threshold-grouped AP without an extra dependency."""
    y, p = np.asarray(y, dtype=bool), np.asarray(p)
    if y.size == 0:
        return dict(auc=np.nan, average_precision=np.nan, prevalence=np.nan, brier=np.nan)
    positives, negatives = int(y.sum()), int((~y).sum())
    auc = ((rankdata(p).astype(np.float64)[y].sum() - positives*(positives+1)/2)/(positives*negatives)
           if positives and negatives else np.nan)
    order = np.argsort(-p, kind="stable")
    sorted_p, sorted_y = p[order], y[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_p) != 0), len(y)-1]
    tp = np.cumsum(sorted_y)[ends]
    ap = (np.sum(np.diff(np.r_[0, tp]) * tp / (ends+1)) / positives if positives else np.nan)
    return dict(auc=float(auc), average_precision=float(ap), prevalence=float(y.mean()),
                brier=float(np.mean((y-p)**2)))


def fit_standardized(features, history, name, origin=72, start=24, validation_hours=12,
                     checkpoints=(0, 25, 100, 300), seed=42, linear=False, selection="bce",
                     model_factory=StandardizedModel):
    history = np.where(np.asarray(history) < origin, history, np.inf)
    train = examples(features, history, range(start, origin-validation_hours), name)
    valid = examples(features, history, range(origin-validation_hours, origin), name)

    def initialize(data):
        torch.manual_seed(seed)
        rate = float((data[1].sum()+.5)/(len(data[1])+1))
        model = model_factory(name, data[0], rate, linear)
        # No L2 penalty on the rare-event intercept. Same likelihood objective,
        # scaled by prevalence to avoid tiny absolute gradients.
        return model, torch.optim.Adam(model.parameters(), lr=.01), rate

    model, optimizer, rate = initialize(train)
    rows = []
    for epoch in range(max(checkpoints)+1):
        if epoch in checkpoints:
            with torch.no_grad():
                logits = model(valid[0])
                bce = float(F.binary_cross_entropy_with_logits(logits, valid[1]))
            row = dict(epoch=epoch, validation_bce=bce)
            if selection == "curve":
                curves, _ = rollout(model, features, history, origin-validation_hours,
                                    origin, runs=20, seed=seed+20000)
                truth = cumulative_counts(history, np.arange(origin-validation_hours+1, origin+1))
                row["validation_curve_rmse"] = float(np.sqrt(np.mean((curves.mean(0)[1:]-truth)**2)))
            rows.append(row)
        if epoch < max(checkpoints):
            optimizer.zero_grad()
            (F.binary_cross_entropy_with_logits(model(train[0]), train[1])/rate).backward()
            optimizer.step()
    key = "validation_bce" if selection == "bce" else "validation_curve_rmse"
    selected = min(rows, key=lambda row: row[key])
    full = examples(features, history, range(start, origin), name)
    model, optimizer, rate = initialize(full)
    for _ in range(selected["epoch"]):
        optimizer.zero_grad()
        (F.binary_cross_entropy_with_logits(model(full[0]), full[1])/rate).backward()
        optimizer.step()
    model.eval()
    return model, dict(selected), pd.DataFrame(rows)


@torch.inference_mode()
def observed_state_diagnostic(model, features, history, origin, end):
    """One-step scores with observed history refreshed each hour; NOT a forecast."""
    probabilities, labels, counts = [], [], []
    for hour in range(origin, end):
        risk = history >= hour
        x = torch.from_numpy(features.inputs(history, hour, model.name)[0, risk])
        p = torch.sigmoid(model(x)).numpy()
        y = ((history >= hour) & (history < hour+1))[risk]
        probabilities.append(p)
        labels.append(y)
        local = ranking_metrics(y, p)
        counts.append(dict(hour=hour, expected_new=float(p.sum()), observed_new=int(y.sum()),
                           auc=local["auc"], average_precision=local["average_precision"],
                           prevalence=local["prevalence"]))
    metrics = ranking_metrics(np.concatenate(labels), np.concatenate(probabilities))
    hourly = pd.DataFrame(counts)
    metrics["one_step_count_rmse"] = float(np.sqrt(np.mean((hourly.expected_new-hourly.observed_new)**2)))
    metrics["mean_within_hour_auc"] = float(hourly.auc.mean())
    return metrics, hourly


def audit_coverage(activity, graph_seeds):
    """Descriptive all-week audit, never used as a model input or for selection."""
    first_events = activity[activity.kind == "RT"].sort_values("hour").drop_duplicates("actor")
    samples = []
    for seed in graph_seeds:
        graph,nodes,_ = sample_social(ROOT/"data/higgs-social_network.edgelist.gz",5000,seed,ROOT/".cache")
        samples.append(dict(seed=seed,graph=graph,nodes=nodes,full=np.zeros(len(nodes),dtype=np.int64)))
    for chunk in pd.read_csv(ROOT/"data/higgs-social_network.edgelist.gz",sep=r"\s+",header=None,dtype="int32",chunksize=1_000_000):
        # Raw follower -> followed: row[0] is the recipient of influence.
        counts = chunk[0].value_counts()
        for sample in samples:
            sample["full"] += counts.reindex(sample["nodes"],fill_value=0).to_numpy()
    rows = []
    for sample in samples:
        graph,nodes,full = sample["graph"],sample["nodes"],sample["full"]
        history = first_retweet_hours(activity,nodes)
        events = first_events[first_events.actor.isin(nodes)]
        internal = np.asarray(graph.sum(0)).ravel()
        hourly = np.histogram(history[np.isfinite(history)],bins=np.arange(169))[0]
        rows.append(dict(graph_seed=sample["seed"], edges=graph.nnz,
            observed_adopters=int(np.isfinite(history).sum()),
            train_adopters=int(((history>=24)&(history<72)).sum()),
            train_hourly_max=int(hourly[24:72].max()),test_hourly_max=int(hourly[72:].max()),
            mean_retained_incoming_fraction=float(np.mean(internal/np.maximum(full,1))),
            edge_retention=float(internal.sum()/full.sum()),
            first_rt_target_outside_sample_fraction=float((~events.target.isin(nodes)).mean())))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", default=["original", "standardized", "log-count", "logistic"])
    parser.add_argument("--models", nargs="+", default=["MLP", "GNN", "GNN shuffled"])
    parser.add_argument("--origins", type=int, nargs="+", default=[72])
    parser.add_argument("--graph-seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--fit-runs", type=int, default=10)
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--horizon", type=int, default=96)
    parser.add_argument("--selection", choices=["bce", "curve"], default="bce")
    parser.add_argument("--audit-coverage", action="store_true", help="Only audit missing incoming edges and first-retweet sources")
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/microscopic/results/investigation")
    args = parser.parse_args()
    if any(v not in ("original", "optimized", "standardized", "log-count", "logistic", "hazard") for v in args.variants):
        parser.error("Unknown variant")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    source_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("*.py")}
    activity = load_activity(ROOT / "data/higgs-activity_time.txt.gz")
    if args.audit_coverage:
        coverage = audit_coverage(activity,args.graph_seeds)
        (args.output/"coverage.json").write_text(json.dumps(coverage,indent=2)+"\n")
        print(json.dumps(coverage,indent=2))
        return
    scores, curves_out, selections, validation, diagnostics, hourly_out, node_predictions, data_audit = [], [], [], [], [], [], [], []
    for graph_seed in args.graph_seeds:
        graph, nodes, meta = sample_social(ROOT / "data/higgs-social_network.edgelist.gz", 5000, graph_seed, ROOT/".cache")
        history = first_retweet_hours(activity, nodes)
        for hour in range(24,168):
            risk = history >= hour
            exposure = np.asarray(graph.T @ (history < hour).astype(float)).ravel()
            target = (history >= hour) & (history < hour+1)
            data_audit.append(dict(graph_seed=graph_seed, hour=hour, at_risk=int(risk.sum()),
                new_adopters=int(target.sum()), incoming_exposure_zero=int((target & (exposure == 0)).sum())))
        for origin in args.origins:
            end = min(origin+args.horizon, 168)
            past = np.where(history < origin, history, np.inf)
            hours = np.arange(origin, end+1)
            observed = cumulative_counts(history, hours)
            best, _ = fit_baselines(graph, past, 24, origin, args.fit_runs, 42)
            for seed in args.seeds:
                common = dict(graph_seed=graph_seed, origin=origin, end=end, seed=seed)
                baselines = {row.model: ensemble(graph, past < origin, hours-origin, row.model,
                    row.parameter, row.step_hours, args.runs, seed+10000) for row in best.itertuples()}
                # Fixed recent-rate baseline: only pre-origin 3-hour rate is used.
                recent_rate = ((past >= origin-3) & (past < origin)).sum()/3
                baselines["Recent rate"] = np.minimum(len(nodes), observed[0]+recent_rate*(hours-origin))[None, :]
                for name, values in baselines.items():
                    row = evaluate_curves({name: values}, observed, hours, origin).iloc[0].to_dict()
                    scores.append(dict(common, variant="baseline", **row))
                    curves_out.append(pd.DataFrame(dict(common, variant="baseline", model=name, hour=hours,
                                                         observed=observed, predicted=values.mean(0))))
                for variant in args.variants:
                    features = CountFeatures(graph) if variant in ("log-count", "logistic") else Features(graph)
                    for name in args.models:
                        print(f"graph={graph_seed} origin={origin} seed={seed} {variant} {name}", flush=True)
                        if variant == "original":
                            model, chosen, log = original_fit(features, past, name, origin=origin, seed=seed)
                        else:
                            checkpoints = tuple(sorted({0, min(25,args.max_epochs), min(100,args.max_epochs), args.max_epochs}))
                            model, chosen, log = fit_standardized(features, past, name, origin=origin,
                                checkpoints=checkpoints, seed=seed, linear=variant=="logistic", selection=args.selection,
                                model_factory={"hazard":HazardModel, "optimized":UnscaledModel}.get(variant,StandardizedModel))
                        label = dict(common, variant=variant, model=name)
                        selections.append({**label, **chosen})
                        validation.append(log.assign(**label))
                        values, times = rollout(model, features, past, origin, end, args.runs, seed+10000)
                        row = evaluate_curves({name: values}, observed, hours, origin).iloc[0].to_dict()
                        scores.append(dict(common, variant=variant, **row))
                        curves_out.append(pd.DataFrame(dict(label, hour=hours, observed=observed, predicted=values.mean(0))))
                        diagnostic, hourly = observed_state_diagnostic(model, features, history, origin, end)
                        diagnostics.append(dict(label, **diagnostic))
                        hourly_out.append(hourly.assign(**label))
                        # Actual autonomous adopter marginals; no refreshed test states.
                        risk = past == np.inf
                        p = (times < end).mean(0)
                        y = history < end
                        node_predictions.append(pd.DataFrame(dict(label, node_id=nodes[risk], probability=p[risk],
                                                                  adopted=y[risk].astype(int))))
                        print(f"  curve RMSE={row['test_rmse']:.1f}, epoch={chosen['epoch']}, observed-state AUC={diagnostic['auc']:.3f}", flush=True)
                        # Save partial progress after each fit, including poor candidates.
                        pd.DataFrame(scores).to_csv(args.output/"metrics.csv", index=False)
                        pd.DataFrame(selections).to_csv(args.output/"selected.csv", index=False)
    for filename, frames in (("curves",curves_out), ("validation",validation), ("observed_state_hourly",hourly_out),
                             ("node_predictions",node_predictions)):
        pd.concat(frames, ignore_index=True).to_csv(args.output/f"{filename}.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(args.output/"observed_state_metrics.csv", index=False)
    pd.DataFrame(data_audit).to_csv(args.output/"data_audit.csv", index=False)
    manifest = dict(settings={**vars(args), "output": str(args.output)},
        status="Exploratory ablation on an already inspected event; not independent confirmation",
        selection="All feature scaling, fitting and checkpoint selection use strictly pre-origin observations",
        source_sha256=source_hashes)
    (args.output/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(f"Saved all candidate results to {args.output}")


if __name__ == "__main__":
    main()
