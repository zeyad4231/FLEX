"""Figure 1 of the FR3 addendum: rq2_franka.json as five small panels (vector PDF, no API calls).

Usage:
  python src/fig_fr3_rq2.py    # results/rq2_franka.json -> docs/fig_fr3_rq2.pdf
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "fig_fr3_rq2.pdf"
# Drawing order: FLEX+V thick and first, FLEX last, so FLEX stays visible where they are equal.
STYLE = [  # method, label, colour, marker, line width, marker size
    ("FLEX+V", "FLEX+V (ours)", "#e87ba4", "P", 3.2, 5.5),
    ("ALGAE", "ALGAE", "#eb6834", "s", 1.3, 3.6),
    ("MFE", "MFE", "#1baf7a", "^", 1.3, 3.6),
    ("USF", "USF", "#eda100", "D", 1.3, 3.6),
    ("FLEX", "FLEX", "#2a78d6", "o", 1.3, 3.6),
]

plt.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42})
rows = json.loads((ROOT / "results" / "rq2_franka.json").read_text())
fig, axes = plt.subplots(1, 5, figsize=(6.6, 1.75), sharey=True)
for method, label, color, marker, lw, ms in STYLE:
    M = np.array([r["matrix"] for r in rows if r["method"] == method])
    assert M.shape == (5, 6, 5), (method, M.shape)  # seeds, feature set after stage k, tested on stage j
    for j, ax in enumerate(axes):
        ax.plot(range(6), M[:, :, j].mean(0), color=color, marker=marker, lw=lw, ms=ms, label=label)
for j, ax in enumerate(axes):
    ax.set_title(f"Tested on stage {j + 1}", fontsize=8)
    ax.set_ylim(0.7, 1.02)
    ax.set_xticks(range(6), [f"$\\Phi^{k}$" for k in range(6)])
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=7, length=2)
axes[0].set_ylabel("normalized reward")
handles, labels = axes[0].get_legend_handles_labels()
order = [4, 1, 2, 3, 0]  # FLEX first
fig.legend([handles[i] for i in order], [labels[i] for i in order], ncol=5, loc="lower center",
           frameon=False, fontsize=8)
fig.subplots_adjust(left=0.075, right=0.995, top=0.9, bottom=0.27, wspace=0.12)
fig.savefig(OUT)
print("saved", OUT)
