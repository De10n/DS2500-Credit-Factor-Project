import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from model import shared_frames

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = RES / "figures"
INK, MUTED, GRAY, ACCENT, GRID, LINE = "#1F2933", "#52606D", "#B8C2CC", "#2F7DE1", "#E4E7EB", "#E05A4E"
COL = {"German": "#7B8794", "Taiwan": "#2F7DE1", "HMEQ": "#F0A202"}
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.titleweight": "bold",
                     "axes.titlesize": 11, "axes.titlelocation": "left"})

TRAIT_NAMES = {"checking": "Checking account balance", "savings/bonds": "Savings",
               "employment": "Years at current job", "other_debtors": "Co-applicant or guarantor",
               "foreign_worker": "Foreign worker *", "property": "Property owned",
               "installment_rate": "Payment as share of income", "credit_history": "Credit history",
               "duration(months)": "Loan length", "telephone": "Has a phone",
               "existing_credits": "Loans already at this bank", "age": "Age",
               "residence_since": "Years at current home", "personal_status": "Sex and marital status *",
               "other_installments": "Other payment plans", "housing": "Rent or own home",
               "purpose": "Loan purpose", "Credit_amount": "Loan amount",
               "liable_people": "Number of dependents", "job": "Job type"}


def tidy(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def save(fig, name):
    ax = fig.axes[0]
    if len(fig.axes) == 1 and ax.get_title(loc="left"):
        fig.suptitle(ax.get_title(loc="left"), x=0.01, ha="left", fontweight="bold", fontsize=11)
        ax.set_title("", loc="left")
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"Saved {FIG / name}")


def bad_rate_bars(labels, rates, overall, title, name, xlabel="Share who went bad (%)", ref="All borrowers"):
    fig, ax = plt.subplots(figsize=(7, 0.55 * len(rates) + 1.6))
    hi = max(range(len(rates)), key=lambda i: rates[i])
    cols = [ACCENT if i == hi else GRAY for i in range(len(rates))]
    y = list(range(len(rates)))[::-1]
    ax.barh(y, rates, color=cols, height=0.62)
    for yi, v in zip(y, rates):
        ax.text(v + 0.8, yi, f"{v:.1f}%", va="center", fontsize=9)
    ax.axvline(overall, color=INK, ls=(0, (4, 3)), lw=1.1, label=f"{ref}: {overall:.1f}%")
    ax.set_yticks(y, labels)
    ax.set_xlim(0, max(rates) * 1.2)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right" if hi == len(rates) - 1 else "lower right")
    tidy(ax)
    save(fig, name)


def dataset_balance(g, t, h):
    rates = {"German Credit\n(1,000 applicants)": g["bad_credit"].mean() * 100,
             "Taiwan credit cards\n(30,000 cardholders)": (t["Default"] == "Yes").mean() * 100,
             "HMEQ home equity\n(5,960 loans)": h["BAD"].mean() * 100}
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.bar(list(rates), list(rates.values()), color=list(COL.values()), width=0.55)
    for i, v in enumerate(rates.values()):
        ax.text(i, v + 0.8, f"{v:.1f}%", ha="center", fontsize=10)
    ax.set_ylim(0, 40)
    ax.set_ylabel("Share labelled bad (%)")
    ax.set_title("Figure 1. Bad outcomes are the minority in all three datasets")
    tidy(ax, "y")
    save(fig, "fig01_bad_rate_by_dataset.png")
    return rates


def german_eda(g):
    overall = g["bad_credit"].mean() * 100
    chk = g.groupby("checking")["bad_credit"].mean() * 100
    bad_rate_bars(["Overdrawn (below 0 DM)", "0 to 200 DM", "200 DM or more", "No checking account"],
                  [chk["< 0 DM"], chk["0 to < 200 DM"],
                   chk[">= 200 DM / salary assignments for at least 1 year"], chk["no checking account"]],
                  overall, "Figure 2. German Credit: bad rate by checking balance",
                  "fig02_german_checking.png")
    sav = g.groupby("savings/bonds")["bad_credit"].mean() * 100
    bad_rate_bars(["Under 100 DM", "100 to 500 DM", "500 to 1,000 DM", "1,000 DM or more", "Unknown / none"],
                  [sav["< 100 DM"], sav["100 to < 500 DM"], sav["500 to < 1000 DM"], sav[">= 1000 DM"],
                   sav["unknown / no savings account"]],
                  overall, "Figure 3. German Credit: bad rate by savings", "fig03_german_savings.png")
    dur = g.groupby(pd.cut(g["duration(months)"], [0, 12, 24, 36, 72]), observed=True)["bad_credit"].mean() * 100
    bad_rate_bars(["Up to 1 year", "1 to 2 years", "2 to 3 years", "Over 3 years"], list(dur), overall,
                  "Figure 4. German Credit: bad rate by loan length", "fig04_german_loan_length.png")
    return chk, sav


def other_eda(t, h):
    y = (t["Default"] == "Yes").astype(int)
    pay = y.groupby(pd.cut(t["PAY_1"], [-3, 0, 1, 8]), observed=True).mean() * 100
    bad_rate_bars(["No payment delay", "1 month late", "2 or more months late"], list(pay), y.mean() * 100,
                  "Figure 5. Taiwan: default rate by last month's payment", "fig05_taiwan_payment_status.png",
                  xlabel="Share of cardholders who defaulted next month (%)", ref="All cardholders")
    d = h["BAD"].groupby(pd.cut(h["DELINQ"], [-1, 0, 1, 2, 100]), observed=True).mean() * 100
    bad_rate_bars(["None", "1", "2", "3 or more"], list(d), h["BAD"].mean() * 100,
                  "Figure 6. HMEQ: bad rate by number of past delinquent credit lines", "fig06_hmeq_delinquency.png",
                  ref="All loans")
    names = {"DEBTINC": "Debt-to-income ratio", "DEROG": "Major negative reports",
             "DELINQ": "Delinquent credit lines", "MORTDUE": "Mortgage still owed", "YOJ": "Years at current job",
             "NINQ": "Recent credit inquiries", "CLAGE": "Age of oldest credit line", "JOB": "Job type",
             "REASON": "Loan reason", "CLNO": "Number of credit lines", "VALUE": "Property value",
             "LOAN": "Loan amount"}
    miss = (h.drop(columns="BAD").isna().mean() * 100).sort_values()
    miss = miss[miss > 0]
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.barh([names[n] for n in miss.index], miss.values,
            color=[ACCENT if n == "DEBTINC" else GRAY for n in miss.index], height=0.62)
    for i, v in enumerate(miss.values):
        ax.text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=9)
    ax.set_xlim(0, miss.max() * 1.2)
    ax.set_xlabel("Share of loans with this field blank (%)")
    ax.set_title("Figure 7. HMEQ: missing values by field (raw data)")
    tidy(ax)
    save(fig, "fig07_hmeq_missing.png")
    blank_rows = h.drop(columns="BAD").isna().any(axis=1).mean() * 100
    return pay, d, blank_rows


def model_metrics(metrics):
    p = metrics["TP"].add(metrics["FN"]).iloc[0] / metrics[["TN", "FP", "FN", "TP"]].sum(axis=1).iloc[0]
    rows = metrics.set_index("model")[["recall", "precision", "f1", "accuracy"]].copy()
    rows.loc['Always guess "bad"'] = [1, p, 2 * p / (1 + p), p]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    width = 0.26
    cols = [ACCENT, "#7FB0F0", GRAY]
    for i, (name, r) in enumerate(rows.iterrows()):
        x = [j + (i - 1) * width for j in range(4)]
        ax.bar(x, r.values, width, label=name, color=cols[i])
        for xi, v in zip(x, r.values):
            ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(range(4), ["Recall", "Precision", "F1 score", "Accuracy"])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score on 300 held-out German applicants")
    ax.set_title("Figure 8. Model scores on the German test set")
    ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper right")
    tidy(ax, "y")
    save(fig, "fig08_model_metrics.png")


def confusion_matrices(metrics):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    for ax, (_, r) in zip(axes, metrics.iterrows()):
        cm = [[r.TN, r.FP], [r.FN, r.TP]]
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, int(cm[i][j]), ha="center", va="center", fontsize=14,
                        color="white" if cm[i][j] > 100 else INK)
        ax.set_xticks([0, 1], ["Predicted good", "Predicted bad"])
        ax.set_yticks([0, 1], ["Actually good", "Actually bad"])
        ax.set_title(r.model, loc="center")
    fig.suptitle("Figure 9. Confusion matrices on the German test set (300 applicants)", fontweight="bold",
                 x=0.02, ha="left", fontsize=11)
    save(fig, "fig09_confusion_matrices.png")


def top_coefficients(top):
    t = top.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    names = [TRAIT_NAMES[v] + (": " + c.split("=", 1)[1] if "=" in c else "") for v, c in zip(t["variable"], t["column"])]
    ax.barh(names, t["coef"],
            color=[LINE if r else ACCENT for r in t["raises_risk"]], height=0.62)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("Weight (standardized); above 0 raises risk")
    ax.set_title("Figure 10. Strongest logistic regression weights")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=LINE, label="Raises risk"),
                       plt.Rectangle((0, 0), 1, 1, color=ACCENT, label="Lowers risk")],
              frameon=False, fontsize=8.5, loc="lower left")
    tidy(ax)
    save(fig, "fig10_top_coefficients.png")


def trait_ranking(single):
    r = single.sort_values("f1")
    bar = r["flag_everyone_f1"].iloc[0]
    clear = r["beats_flag_everyone"] & (r["share_flagged"] < 0.9)
    cols = [LINE if s else (ACCENT if c else GRAY) for s, c in zip(r["sensitive"], clear)]
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.barh([TRAIT_NAMES[v] for v in r["variable"]], r["f1"], color=cols, height=0.68)
    for i, v in enumerate(r["f1"]):
        ax.text(v + 0.005, i, f"{v:.2f}", va="center", fontsize=8.5)
    ax.axvline(bar, color=INK, ls=(0, (4, 3)), lw=1.1)
    ax.set_xlim(0, 0.85)
    ax.set_xlabel("Test F1 score using only this trait (higher is better)")
    ax.set_title("Figure 11. German Credit: F1 of each trait on its own")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=ACCENT, label="Clearly beats flagging everyone"),
                       plt.Rectangle((0, 0), 1, 1, color=GRAY, label="Does not (or only by flagging 90%+)"),
                       plt.Rectangle((0, 0), 1, 1, color=LINE, label="* Sensitive, fairness check only"),
                       plt.Line2D([], [], color=INK, ls=(0, (4, 3)), label=f"Flag everyone as bad: {bar:.2f}")],
              frameon=False, fontsize=8.5, loc="lower right")
    tidy(ax)
    save(fig, "fig11_single_trait_f1.png")


def carryover(alone, together):
    alone = alone.assign(gap=alone["f1"] - alone["flag_everyone_f1"])
    lr = together[together["model"] == "Logistic regression"]
    lr = lr.assign(gap=lr["f1"] - lr["flag_everyone_f1"])
    rows = [("debt_burden", "Debt burden"), ("years_at_job", "Years at current job"), ("age", "Age"),
            ("late_payment", "Late payment"), ("amount", "Loan amount"),
            ("ALL_T", "All four (Taiwan set)"), ("ALL_H", "All four (HMEQ set)")]
    fig, ax = plt.subplots(figsize=(9, 4))
    n = len(rows)
    ax.axvspan(0, 0.15, color="#FDECEA", zorder=0)
    for i, (key, _) in enumerate(rows):
        y = n - 1 - i
        if key == "ALL_T":
            d = lr[lr["variables"].str.contains("age")]
        elif key == "ALL_H":
            d = lr[lr["variables"].str.contains("years_at_job")]
        else:
            d = alone[alone["variables"] == key]
        ax.axhline(y, color=GRID, lw=0.8, zorder=1)
        for ds, dy in [("German", 0.17), ("Taiwan", 0), ("HMEQ", -0.17)]:
            g = d[d["dataset"] == ds]["gap"]
            ax.scatter(g, [y + dy] * len(g), s=60, color=COL[ds], edgecolor="white", zorder=4,
                       label=ds if i == 0 or (key == "years_at_job" and ds == "HMEQ") else None)
    ax.axvline(0, color=LINE, ls=(0, (4, 3)), lw=1.1)
    ax.set_yticks(range(n), [r[1] for r in rows][::-1])
    ax.set_xlim(-0.2, 0.13)
    ax.set_xlabel("F1 minus the flag-everyone F1 (right of the red line = better)")
    ax.set_title("Figure 12. Trained on German: do the signals carry over to other lenders?")
    handles, labels = ax.get_legend_handles_labels()
    keep = dict(zip(labels, handles))
    ax.legend([keep[k] for k in COL if k in keep], [k for k in COL if k in keep], title="Tested on",
              frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.01, 1))
    tidy(ax)
    save(fig, "fig12_carryover.png")


def late_payment(german, others):
    data = {"German": german, **others}
    late = {k: df.loc[df["late_payment"] == 1, "bad"].mean() * 100 for k, df in data.items()}
    rest = {k: df.loc[df["late_payment"] == 0, "bad"].mean() * 100 for k, df in data.items()}
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = range(len(data))
    ax.bar([i - 0.18 for i in x], list(late.values()), 0.36, color=LINE, label="Has a past late payment")
    ax.bar([i + 0.18 for i in x], list(rest.values()), 0.36, color=GRAY, label="No past late payment")
    for i, k in enumerate(data):
        ax.text(i - 0.18, late[k] + 1, f"{late[k]:.1f}%", ha="center", fontsize=9)
        ax.text(i + 0.18, rest[k] + 1, f"{rest[k]:.1f}%", ha="center", fontsize=9)
    ax.set_xticks(list(x), list(data))
    ax.set_ylim(0, 60)
    ax.set_ylabel("Share who went bad (%)")
    ax.set_title("Figure 13. Bad rate with vs without a past late payment")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    tidy(ax, "y")
    save(fig, "fig13_late_payment_by_dataset.png")
    return late, rest


def fairness(g):
    ps = g.groupby("personal_status")["bad_credit"].mean() * 100
    ages = pd.cut(g["age"], [0, 25, 35, 50, 100], labels=["25 and under", "26 to 35", "36 to 50", "Over 50"])
    ag = g.groupby(ages, observed=True)["bad_credit"].mean() * 100
    overall = g["bad_credit"].mean() * 100
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    labels = {"female: divorced/separated/married": "Female (div./sep./married)",
              "male: single": "Male, single", "male: married/widowed": "Male, married/widowed",
              "male: divorced/separated": "Male, divorced/separated"}
    for ax, s, title in [(axes[0], ps.rename(labels), "By sex and marital status (not used to predict)"),
                         (axes[1], ag, "By age group (age is a model input)")]:
        s = s.sort_values()
        ax.barh(s.index.astype(str), s.values, color=[ACCENT if v == s.max() else GRAY for v in s], height=0.6)
        for i, v in enumerate(s.values):
            ax.text(v + 0.6, i, f"{v:.0f}%", va="center", fontsize=9)
        ax.axvline(overall, color=INK, ls=(0, (4, 3)), lw=1.1)
        ax.set_xlim(0, 52)
        ax.set_xlabel("Share rated bad (%)")
        ax.set_title(title, fontsize=10, fontweight="normal")
        tidy(ax)
    fig.suptitle(f"Figure 14. German Credit fairness check: bad rate by group (dashed line = all applicants, {overall:.0f}%)", fontweight="bold",
                 x=0.02, ha="left", fontsize=11)
    save(fig, "fig14_fairness_check.png")
    return ps, ag


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    g = pd.read_csv(ROOT / "German_data_cleaned.csv")
    t = pd.read_csv(ROOT / "Taiwan_data_cleaned_original_schema.csv")
    h = pd.read_csv(ROOT / "hmeq.csv")
    metrics = pd.read_csv(RES / "metrics.csv")

    balance = dataset_balance(g, t, h)
    chk, sav = german_eda(g)
    pay, delinq, blank_rows = other_eda(t, h)
    model_metrics(metrics)
    confusion_matrices(metrics)
    top_coefficients(pd.read_csv(RES / "top_traits.csv"))
    trait_ranking(pd.read_csv(RES / "single_variable_f1.csv"))
    carryover(pd.read_csv(RES / "shared_variables_single.csv"), pd.read_csv(RES / "shared_variables_models.csv"))
    late, rest = late_payment(*shared_frames())
    ps, ag = fairness(g)

    print("\nNumbers behind the figures:")
    print("Bad rate by dataset (%):", {k.split(chr(10))[0]: round(float(v), 1) for k, v in balance.items()})
    print(f"HMEQ rows with at least one blank field: {blank_rows:.1f}%")
    print("German bad rate by checking (%):", chk.round(1).to_dict())
    print("German bad rate by savings (%):", sav.round(1).to_dict())
    print("Bad rate with / without past late payment (%):",
          {k: (round(float(late[k]), 1), round(float(rest[k]), 1)) for k in late})
    print("German bad rate by personal_status (%):", ps.round(1).to_dict())
    print("German bad rate by age group (%):", ag.round(1).to_dict())
    print("Logistic regression false positives:", int(metrics.loc[0, "FP"]), "of",
          int(metrics.loc[0, "FP"] + metrics.loc[0, "TN"]), "good applicants")
