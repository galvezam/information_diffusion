"""Build the Protocol C figure and table rows from the notebook's results.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "final_paper" / "figures"
DATASETS = ("Higgs", "Reddit", "MemeTracker")
MODELS = {"ic": ("IC", "#d97706", "o"), "lt": ("LT", "#b64a82", "s")}


def write_tables(results):
    rows = []
    for dataset in DATASETS:
        data = results["datasets"][dataset]
        for key, (name, _, _) in MODELS.items():
            score = data["scores"][key]
            param = f"$p={data['p']:g}$" if key == "ic" else rf"$\tau={data['tau']:g}$"
            rows.append(" & ".join([
                dataset if key == "ic" else "", name, param,
                f"{score['seed_only']:.1%}".replace("%", r"\%"),
                f"{score['W1_logsize']:.3f} [{score['W1_lo']:.3f}, {score['W1_hi']:.3f}]",
                f"{score['KS']:.3f}", f"${score['d_t50']:+.3f}$",
                f"{score['curve_L1']:.3f}", f"${score['rho']:+.3f}$",
            ]) + r" \\")
    (OUT / "cascade_rows.tex").write_text("\n".join(rows) + "\n")

    rows = []
    scores = results["higgs"]["gnn_node_level"]
    ranks = results["higgs"]["seed_ranking"]
    for label, name in [("GNN", "Diffusion GNN"), ("Platt GNN", "Diffusion GNN (Platt)"),
                        ("LT", "Linear Threshold"), ("IC", "Independent Cascade"),
                        ("PageRank", "Pagerank"), ("Degree", "Degree")]:
        vals = [scores[m][name] for m in ("ROC_AUC", "Avg_Precision", "Brier", "ECE")]
        rows.append(" & ".join([label, *(f"{v:.3f}" for v in vals),
                                f"{ranks['spearman_rho'][name]:.3f}"]) + r" \\")
    (OUT / "node_rows.tex").write_text("\n".join(rows) + "\n")


def write_figure(results):
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 8, "axes.titlesize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888",
        "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.1), layout="constrained")
    panels = [("W1_logsize", "W1", r"$W_1(\log_{10} S)$"),
              ("d_t50", "d_t50", r"$\Delta t_{50}$")]
    for ax, (metric, prefix, title) in zip(axes, panels):
        for key, (label, color, marker) in MODELS.items():
            for i, dataset in enumerate(DATASETS):
                row = results["datasets"][dataset]["scores"][key]
                x = i + (-.13 if key == "ic" else .13)
                ax.plot([x, x], [row[prefix + "_lo"], row[prefix + "_hi"]],
                        lw=1.5, color=color, solid_capstyle="round")
                ax.plot(x, row[metric], marker=marker, linestyle="none", color=color,
                        markeredgecolor="white", markeredgewidth=.6,
                        label=label if i == 0 else None)
        ax.set_xticks(range(3), ["Higgs", "Reddit", "Meme-\nTracker"])
        ax.set_xlim(-.47, 2.47)
        ax.set_title(title)
        ax.grid(axis="y", color="#e6e6e6", lw=.6)
        ax.set_axisbelow(True)
    axes[0].set_ylim(bottom=0)
    axes[1].axhline(0, color="#777", lw=.7)
    axes[0].legend(frameon=False, loc="best", handlelength=.8, fontsize=7)
    fig.savefig(OUT / "crossdataset.pdf", bbox_inches="tight", pad_inches=.02)
    plt.close(fig)


if __name__ == "__main__":
    results = json.loads((ROOT / "results.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    write_tables(results)
    write_figure(results)
