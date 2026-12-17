"""Cross-dataset figure for the cascade-level audit (Protocol C).

Point estimates come from ../results.json. results.json stores bootstrap CIs only
for Higgs, so the Reddit and MemeTracker 95% CIs below are copied from the
executed notebook's printed score tables (cells 4.5 and 5.4, seed 4352).

Run (any environment with numpy + matplotlib):
    python paper/make_crossdataset_figure.py      # from final_project/
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
results = json.loads((ROOT / "results.json").read_text().replace("NaN", "null"))

rows = {(r["dataset"], r["model"]): r for r in results["cross_dataset"]}
higgs = results["higgs"]["scores"]
# (W1 lo, W1 hi, dt50 lo, dt50 hi)
CI = {
    ("Higgs Twitter", "Independent Cascade"): (higgs["ic"]["W1_lo"], higgs["ic"]["W1_hi"],
                                               higgs["ic"]["d_t50_lo"], higgs["ic"]["d_t50_hi"]),
    ("Higgs Twitter", "Linear Threshold"): (higgs["lt"]["W1_lo"], higgs["lt"]["W1_hi"],
                                            higgs["lt"]["d_t50_lo"], higgs["lt"]["d_t50_hi"]),
    ("Reddit hyperlinks", "Independent Cascade"): (0.161, 0.252, 0.333, 0.500),
    ("Reddit hyperlinks", "Linear Threshold"): (0.178, 0.246, 0.500, 0.500),
    ("MemeTracker", "Independent Cascade"): (0.133, 0.253, -0.307, 0.238),
    ("MemeTracker", "Linear Threshold"): (0.150, 0.279, 0.118, 0.239),
}
DATASETS = ["Higgs Twitter", "Reddit hyperlinks", "MemeTracker"]
SHORT = {"Higgs Twitter": "Higgs", "Reddit hyperlinks": "Reddit", "MemeTracker": "Meme-\nTracker"}
MODELS = {"Independent Cascade": dict(label="IC", color="#eda100", marker="o", offset=-.12),
          "Linear Threshold": dict(label="LT", color="#e87ba4", marker="s", offset=.12)}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#888", "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": .6, "savefig.bbox": "tight",
    "savefig.pad_inches": .02, "pdf.fonttype": 42,
})

fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.9))
for ax, key, (lo_i, hi_i), title in (
        (axes[0], "W1_logsize", (0, 1), r"$W_1(\log_{10}$ size$)$"),
        (axes[1], "d_t50", (2, 3), r"$\Delta t_{50}$ (sim $-$ obs)")):
    for name, style in MODELS.items():
        for i, dataset in enumerate(DATASETS):
            value = rows[(dataset, name)][key]
            lo, hi = CI[(dataset, name)][lo_i], CI[(dataset, name)][hi_i]
            x = i + style["offset"]
            ax.plot([x, x], [lo, hi], color=style["color"], lw=1.4, solid_capstyle="round")
            ax.plot(x, value, style["marker"], color=style["color"], markersize=5,
                    markeredgecolor="white", markeredgewidth=.8,
                    label=style["label"] if i == 0 else None)
    ax.set_xticks(range(len(DATASETS)), [SHORT[d] for d in DATASETS])
    ax.set_xlim(-.5, len(DATASETS) - .5)
    ax.set_title(title)
    ax.grid(axis="x", visible=False)
axes[0].set_ylim(0, .3)
axes[1].axhline(0, color="#888", lw=.7)
axes[0].legend(loc="lower right", frameon=False, handlelength=1.2)
fig.tight_layout(w_pad=1.0)
fig.savefig(OUT / "crossdataset.pdf")
print("wrote", OUT / "crossdataset.pdf")
