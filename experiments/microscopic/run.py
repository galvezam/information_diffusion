"""Run with uv run python -m experiments.microscopic.run; one CPU thread by default."""
import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from diffusion.data import load_activity, sample_social, first_retweet_hours
from .experiment import run_experiment
from .models import FEATURE_NAMES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=5000)
    parser.add_argument("--graph-seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--fit-runs", type=int, default=10)
    parser.add_argument("--start", type=int, default=24)
    parser.add_argument("--origin", type=int, default=72)
    parser.add_argument("--end", type=int, default=168)
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/microscopic/results")
    args = parser.parse_args()
    if args.end > 168:
        parser.error("The observed week ends at hour 168")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    graph, nodes, metadata = sample_social(ROOT / "data/higgs-social_network.edgelist.gz",
                                          args.nodes, args.graph_seed, ROOT / ".cache")
    history = first_retweet_hours(load_activity(ROOT / "data/higgs-activity_time.txt.gz"), nodes)
    result = run_experiment(graph, history, args.start, args.origin, args.end,
                            args.runs, args.fit_runs, tuple(args.seeds))
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    for key in ("metrics", "aggregate_metrics", "gains", "selected", "training",
                "baseline_selected", "baseline_search"):
        result[key].to_csv(out / f"{key}.csv", index=False)
    result["microscopic"]["node_id"] = nodes[result["microscopic"].node_index.to_numpy()]
    result["microscopic"].to_csv(out / "node_predictions.csv", index=False)
    pd.DataFrame(dict(node_id=nodes)).to_csv(out / "nodes.csv", index=False)
    np.savez_compressed(out / "adoption_times.npz", **result["histories"])
    np.savez_compressed(out / "draws.npz", **result["predictions"])
    torch.save(result["weights"], out / "weights.pt")
    curves = []
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    ax.plot(result["hours"], result["observed"], color="black", linewidth=3, label="Observed")
    for name, values in result["predictions"].items():
        mean = values.mean(0)
        low, high = np.quantile(values, [.1, .9], axis=0)
        line, = ax.plot(result["hours"], mean, label=name)
        if name in ("MLP", "GNN"):
            ax.fill_between(result["hours"], low, high, color=line.get_color(), alpha=.12)
        curves.append(pd.DataFrame(dict(model=name, hour=result["hours"], observed=result["observed"],
                                        predicted=mean, p10=low, p90=high)))
    pd.concat(curves).to_csv(out / "curves.csv", index=False)
    ax.set(xlabel="Hour since July 1, 2012 UTC", ylabel="Cumulative first-retweet adopters",
           title=f"Autonomous adoption forecasts from hour {args.origin}\nShading: simulation 10–90% range, not confidence intervals")
    ax.legend()
    for extension in ("png", "svg"):
        fig.savefig(out / f"cumulative_adoption.{extension}", dpi=180)
    plt.close(fig)
    source_files = [*Path(__file__).parent.glob("*.py"), ROOT / "diffusion/data.py",
                    ROOT / "diffusion/evaluation.py", ROOT / "experiments/heuristic/models.py",
                    ROOT / "experiments/heuristic/experiment.py"]
    manifest = dict(settings={**vars(args), "output": str(out)}, sample=metadata,
        features=FEATURE_NAMES, hidden=16, checkpoints=[0, 10, 25, 50, 100], validation_hours=12,
        shuffle_seed=2026, torch_version=torch.__version__, numpy_version=np.__version__,
        source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files},
        activity_sha256=hashlib.sha256((ROOT / "data/higgs-activity_time.txt.gz").read_bytes()).hexdigest(),
        primary_metric="RMSE of ensemble-mean cumulative adoption over boundaries origin+1 through end",
        limitations=["One topology-selected sample and one previously inspected week; exploratory, not a fresh test set.",
                    "Replicate seeds measure training/simulation variation, not independent datasets or statistical significance.",
                    "MLP retains degree features: GNN comparison tests neighbor messages beyond degree and population activity.",
                    "Shuffled control permutes message source identities, not a degree-preserving rewiring.",
                    "IC/LT are closed progressive processes; neural models can adopt without an active neighbor.",
                    "Good cumulative counts alone do not establish accurate adopter identities or causal influence."])
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(result["aggregate_metrics"].to_string(index=False))
    print(f"Results: {out}")


if __name__ == "__main__":
    main()
