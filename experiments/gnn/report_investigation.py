"""Render the saved exploratory results, including failures and controls."""
import os
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT.parents[1]/".cache/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    results = ROOT/"results"
    sweep = pd.read_csv(results/"investigation-sweep/metrics.csv")
    optimization = pd.read_csv(results/"investigation-optimize/metrics.csv")
    rolling = pd.read_csv(results/"investigation-rolling/curves.csv")
    sensitivity = pd.read_csv(results/"investigation-sensitivity/metrics.csv")
    sensitivity_curves = pd.read_csv(results/"investigation-sensitivity/curves.csv")
    cold = pd.read_csv(results/"investigation-sweep/curves.csv")
    hazard = pd.read_csv(results/"investigation-hazard/curves.csv")
    synthetic = pd.read_csv(results/"investigation-synthetic/metrics.csv")
    audit = pd.read_csv(results/"investigation-rolling/data_audit.csv")
    coverage = json.loads((results/"investigation-sweep/coverage.json").read_text())
    out = results/"investigation-report"
    out.mkdir(parents=True, exist_ok=True)

    means = sensitivity.groupby(["graph_seed", "model"]).test_rmse.mean().unstack()
    paired = sensitivity[sensitivity.variant == "log-count"].pivot(index=["graph_seed","seed"],columns="model",values="test_rmse")
    if len(paired) != 9 or paired.isna().any().any():
        raise ValueError("Expected all nine completed graph/seed comparisons")
    paired["mlp_minus_gnn"] = paired.MLP-paired.GNN
    paired["shuffled_minus_gnn"] = paired["GNN shuffled"]-paired.GNN
    pooled = sensitivity_curves.groupby(["graph_seed","model","hour"],as_index=False).agg(
        predicted=("predicted","mean"),observed=("observed","first"))
    pooled = pooled[pooled.hour > 96].copy()
    pooled["squared_error"] = (pooled.predicted-pooled.observed)**2
    pooled_scores = np.sqrt(pooled.groupby(["graph_seed","model"]).squared_error.mean()).unstack()
    means.to_csv(out/"mean_rmse_by_graph.csv")
    pooled_scores.to_csv(out/"pooled_rmse_by_graph.csv")
    paired.to_csv(out/"paired_gains.csv")
    summary = dict(gnn_beats_mlp=int((paired.mlp_minus_gnn>0).sum()),
                   gnn_beats_shuffled=int((paired.shuffled_minus_gnn>0).sum()), comparisons=len(paired),
                   mean_rmse_by_model=sensitivity.groupby("model").test_rmse.mean().to_dict(),
                   mean_rmse_by_graph=means.reset_index().to_dict("records"), coverage=coverage,
                   pooled_rmse_by_graph=pooled_scores.reset_index().to_dict("records"),
                   limitations="Exploratory results from one event; graph samples and training seeds are not independent events.")
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    colors={"Observed":"black", "MLP":"#4678a3", "GNN":"#b45309", "IC":"#777777", "LT":"#8b5f91", "Recent rate":"#15836c", "Hazard GNN":"#ca8a04"}
    fig, axes = plt.subplots(2,2,figsize=(14,10),layout="constrained")
    for ax, frame, title in ((axes[0,0], cold, "Original difficult task: forecast hours 72–168"),
                             (axes[0,1], rolling[rolling.origin==96], "Revised log-count models: forecast hours 96–120")):
        truth=frame.drop_duplicates("hour").sort_values("hour")
        ax.plot(truth.hour,truth.observed,label="Observed",color="black",linewidth=2.5)
        candidates=[("baseline","IC"),("baseline","LT"),("baseline","Recent rate"),
                    ("original" if ax is axes[0,0] else "log-count","MLP"),
                    ("original" if ax is axes[0,0] else "log-count","GNN")]
        for variant,name in candidates:
            data=frame[(frame.variant==variant)&(frame.model==name)].sort_values("hour")
            ax.plot(data.hour,data.predicted,label=name,color=colors[name])
        if ax is axes[0,0]:
            data=hazard[(hazard.variant=="hazard")&(hazard.model=="GNN")]
            ax.plot(data.hour,data.predicted,label="Hazard GNN",color=colors["Hazard GNN"],linestyle="--")
        ax.set(title=title,xlabel="Hour since July 1, 2012 UTC",ylabel="Cumulative adopters (users)")
        ax.legend(fontsize=8,ncol=2)
    candidates=pd.concat([sweep[sweep.variant!="baseline"], optimization[optimization.variant!="baseline"]])
    labels=[f"{r.variant} / {r.model}" for r in candidates.itertuples()]
    axes[1,0].barh(labels,candidates.test_rmse,color="#64748b")
    lt=float(sweep.loc[sweep.model=="LT","test_rmse"].iloc[0])
    axes[1,0].axvline(lt,color=colors["LT"],label="LT reference",linestyle="--")
    axes[1,0].invert_yaxis()
    axes[1,0].set(title="All initial scaling/optimization candidates",xlabel="Cumulative-curve RMSE, hours 73–168 (users)",ylabel="Candidate")
    axes[1,0].legend(fontsize=8)
    ax=axes[1,1]
    for i,(graph,group) in enumerate(paired.groupby(level=0)):
        ax.scatter(group.mlp_minus_gnn,np.full(len(group),i),color=colors["GNN"],s=45)
    ax.axvline(0,color="black",linewidth=1)
    ax.set(yticks=[0,1,2],yticklabels=[f"Graph seed {s}" for s in sorted(paired.index.get_level_values(0).unique())],
           xlabel="MLP RMSE − GNN RMSE (users); positive favors GNN",ylabel="Topology sample",
           title="Hours 96–120: three training seeds per sample")
    fig.suptitle("Higgs investigation: better forecasts do not imply useful graph information",fontsize=15)
    fig.supxlabel("Higgs, July 1–7, 2012 · top panels: graph/training seed 42; neural/IC/LT curves average 20–30 simulations · exploratory",fontsize=9)
    for ext in ("png","svg"):
        fig.savefig(out/f"model_comparison.{ext}",dpi=180)
    plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(13,4.6),layout="constrained")
    data=audit[audit.graph_seed==42]
    axes[0].bar(data.hour,data.new_adopters,color="#64748b",width=1)
    axes[0].axvline(72,color="#b45309",label="Original forecast begins")
    axes[0].set(title="Only 387 training adoptions; unseen peak is 335/hour",xlabel="Hour since July 1, 2012 UTC",ylabel="New first-retweet adopters (users/hour)")
    axes[0].legend(fontsize=8)
    control=synthetic[synthetic.variant=="hazard"]
    axes[1].bar(control.model,control.test_rmse,color=["#64748b","#b45309","#94a3b8"])
    axes[1].set(title="Synthetic positive control: known neighbor-driven diffusion",xlabel="Model (same training/forecast boundaries)",ylabel="Cumulative-curve RMSE (users)")
    fig.supxlabel("Left: observed Higgs sample, graph seed 42. Right: engineered 1,000-node process; software/model check, not real-data evidence.",fontsize=9)
    for ext in ("png","svg"):
        fig.savefig(out/f"data_and_positive_control.{ext}",dpi=180)
    plt.close(fig)
    print(json.dumps(summary,indent=2))
    print(f"Report figures: {out}")


if __name__ == "__main__":
    main()
