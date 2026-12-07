import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"

metrics = pd.read_csv(OUT / "metrics.csv")
top = pd.read_csv(OUT / "top_traits.csv")
single = pd.read_csv(OUT / "single_variable_f1.csv")

fig, ax = plt.subplot_mosaic([["metrics", "cm0", "cm1"],
                              ["coef", "single", "single"]],
                             figsize=(17, 11), constrained_layout=True)

# 1. Metrics vs. the "always good" baseline
m = metrics.set_index("model")[["accuracy", "precision", "recall", "f1"]]
m.T.plot.bar(ax=ax["metrics"], rot=0)
ax["metrics"].axhline(metrics["always_good_accuracy"].iloc[0], ls="--", c="grey",
                      label="Always 'good' accuracy")
ax["metrics"].set_ylim(0, 1)
ax["metrics"].set_title("Test-set performance")
ax["metrics"].legend(fontsize=8)

# 2. Confusion matrices
for key, (_, r) in zip(["cm0", "cm1"], metrics.iterrows()):
    cm = [[r.TN, r.FP], [r.FN, r.TP]]
    a = ax[key]
    a.imshow(cm, cmap="Blues")
    hi = max(max(row) for row in cm) / 2
    for i in range(2):
        for j in range(2):
            a.text(j, i, int(cm[i][j]), ha="center", va="center", fontsize=14,
                   color="white" if cm[i][j] > hi else "black")
    a.set_xticks([0, 1], ["pred good", "pred bad"])
    a.set_yticks([0, 1], ["actual good", "actual bad"])
    a.set_title(r.model)

# 3. Top traits (standardized logistic coefficients)
t = top.head(10).iloc[::-1]
ax["coef"].barh(t["column"], t["coef"],
                color=["tab:red" if r else "tab:blue" for r in t["raises_risk"]])
ax["coef"].axvline(0, c="k", lw=0.8)
ax["coef"].set_title("Top 10 traits (logistic coefficients)")
ax["coef"].legend(handles=[Patch(color="tab:red", label="raises risk"),
                           Patch(color="tab:blue", label="lowers risk")], fontsize=8)

# 4. One-variable models vs. "flag everyone bad"
s = single.iloc[::-1]
colors = ["tab:orange" if sens else ("tab:green" if beats else "lightgrey")
          for sens, beats in zip(s["sensitive"], s["beats_flag_everyone"])]
ax["single"].barh(s["variable"], s["f1"], color=colors)
ax["single"].axvline(s["flag_everyone_f1"].iloc[0], ls="--", c="k")
ax["single"].set_xlabel("Test F1")
ax["single"].set_title("Single-variable models, ranked by F1")
ax["single"].legend(handles=[Patch(color="tab:green", label="beats flag-everyone"),
                             Patch(color="lightgrey", label="doesn't beat it"),
                             Patch(color="tab:orange", label="sensitive variable"),
                             plt.Line2D([], [], ls="--", c="k", label="flag-everyone F1")],
                    fontsize=8, loc="lower right")

fig.savefig(OUT / "model_overview.png", dpi=150)
print(f"Saved {OUT / 'model_overview.png'}")
