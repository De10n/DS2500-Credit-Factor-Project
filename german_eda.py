"""EDA for the German credit data. Uses the TRAIN split only (no test leakage)."""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

os.makedirs("eda_plots", exist_ok=True)
df = pd.read_csv("German_data_cleaned_original_schema.csv")
# same 80/20 stratified split as before (random_state=42); explore the 80% only
df, _ = train_test_split(df, test_size=0.2, stratify=df["bad_credit"], random_state=42)
y = "bad_credit"
num = ["duration(months)", "Credit_amount", "age", "installment_rate",
       "residence_since", "existing_credits", "liable_people"]
cat = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]

# 1. shape, missing, class balance
print("shape:", df.shape, "| missing:", int(df.isna().sum().sum()))
print("bad rate:", round(df[y].mean(), 3), "(1 = bad)\n")

# 2. numeric summary by outcome
print(df.groupby(y)[num].mean().round(2).T, "\n")
print(df[num].describe().round(1).T, "\n")

# 3. bad rate by category level (sorted), with counts
for c in cat:
    t = df.groupby(c)[y].agg(["mean", "count"]).sort_values("mean", ascending=False)
    print(f"--- {c}\n{t.round(3)}\n")

# 4. correlation with outcome (numeric + ordinal)
print("corr with bad_credit:\n", df[num + [y]].corr()[y].drop(y).sort_values().round(3), "\n")

# plots: numeric histograms split by outcome
fig, ax = plt.subplots(1, 3, figsize=(13, 4))
for a, c in zip(ax, ["duration(months)", "Credit_amount", "age"]):
    for v, col in [(0, "tab:blue"), (1, "tab:red")]:
        a.hist(df.loc[df[y] == v, c], bins=20, alpha=.55, color=col, density=True,
               label="good" if v == 0 else "bad")
    a.set_title(c); a.legend()
plt.tight_layout(); plt.savefig("eda_plots/numeric_by_outcome.png", dpi=120); plt.close()

# plots: bad rate by categorical level
fig, ax = plt.subplots(4, 4, figsize=(18, 14))
for a, c in zip(ax.flat, cat):
    r = df.groupby(c)[y].mean().sort_values()
    a.barh(r.index.astype(str), r.values, color="tab:red")
    a.axvline(df[y].mean(), color="k", ls="--", lw=1)
    a.set_title(c, fontsize=9); a.tick_params(labelsize=7)
for a in ax.flat[len(cat):]:
    a.axis("off")
plt.tight_layout(); plt.savefig("eda_plots/bad_rate_by_category.png", dpi=110); plt.close()
print("saved plots to eda_plots/")
