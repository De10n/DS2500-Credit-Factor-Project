import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"


SENSITIVE = ["personal_status", "foreign_worker"]


def load_german(keep_sensitive=False):
    df = pd.read_csv(ROOT / "German_data_cleaned.csv")
    y = df.pop("bad_credit")
    if not keep_sensitive:
        df = df.drop(columns=SENSITIVE)
    df["employment"] = df["employment"].map({"unemployed": 0, "< 1 year": 1, "1 to < 4 years": 2,
                                             "4 to < 7 years": 3, ">= 7 years": 4})
    return df, y


def scores(name, model, y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {"dataset": name, "model": model,
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred),
            "f1": f1_score(y_true, y_pred),
            "always_good_accuracy": 1 - y_true.mean(),
            "TN": tn, "FP": fp, "FN": fn, "TP": tp}


def run():
    X, y = load_german()
    X = pd.get_dummies(X, drop_first=True, dtype=int, prefix_sep="=")
    assert not X.isna().any().any(), "German has blanks"

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    mean, std = X_train.mean(), X_train.std().replace(0, 1)
    X_train, X_test = (X_train - mean) / std, (X_test - mean) / std

    logit = LogisticRegression(max_iter=1000).fit(X_train, y_train)
    rows = [scores("German", "Logistic regression", y_test, logit.predict(X_test))]

    X_fit, X_val, y_fit, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=21)
    best_k = max(range(3, 32, 2), key=lambda k: f1_score(
        y_val, KNeighborsClassifier(n_neighbors=k).fit(X_fit, y_fit).predict(X_val)))
    knn = KNeighborsClassifier(n_neighbors=best_k).fit(X_train, y_train)
    rows.append(scores("German", f"KNN (k={best_k})", y_test, knn.predict(X_test)))

    coefs = pd.DataFrame({"column": X.columns, "coef": logit.coef_[0]})
    coefs["variable"] = coefs["column"].str.split("=").str[0]
    coefs["size"] = coefs["coef"].abs()
    top = coefs.loc[coefs.groupby("variable")["size"].idxmax()].sort_values("size", ascending=False)
    top["raises_risk"] = top["coef"] > 0
    top.insert(0, "dataset", "German")
    return rows, top[["dataset", "variable", "column", "coef", "raises_risk"]]


def rank_single_variables():
    """One logistic regression per variable, ranked by test F1 on the same 70/30 split.

    The cutoff is the training bad rate (about 0.30): at 0.5 a one-variable model
    almost never says "bad", so every F1 would be 0. A variable only helps if its F1
    beats "flag everyone bad", which scores F1 = 2p / (1 + p) with p = test bad rate.
    """
    X, y = load_german(keep_sensitive=True)
    train, test = train_test_split(X.index, test_size=0.3, random_state=42)
    cutoff, p = y[train].mean(), y[test].mean()
    rows = []
    for var in X.columns:
        Xv = pd.get_dummies(X[[var]], drop_first=True, dtype=int)
        mean, std = Xv.loc[train].mean(), Xv.loc[train].std().replace(0, 1)
        X_train, X_test = (Xv.loc[train] - mean) / std, (Xv.loc[test] - mean) / std
        prob = LogisticRegression().fit(X_train, y[train]).predict_proba(X_test)[:, 1]
        row = scores("German", var, y[test], (prob >= cutoff).astype(int))
        row["share_flagged"] = (prob >= cutoff).mean()
        rows.append(row)
    ranked = pd.DataFrame(rows).rename(columns={"model": "variable"}).sort_values("f1", ascending=False)
    ranked["flag_everyone_f1"] = 2 * p / (1 + p)
    ranked["beats_flag_everyone"] = ranked["f1"] > ranked["flag_everyone_f1"]
    ranked["sensitive"] = ranked["variable"].isin(SENSITIVE)
    return ranked


def rank_single_variables_knn():
    X, y = load_german(keep_sensitive=True)
    train, test = train_test_split(X.index, test_size=0.3, random_state=42)
    fit, val = train_test_split(train, test_size=0.2, random_state=21)
    cutoff, p = y[train].mean(), y[test].mean()
    rows = []
    for var in X.columns:
        Xv = pd.get_dummies(X[[var]], drop_first=True, dtype=int)
        mean, std = Xv.loc[train].mean(), Xv.loc[train].std().replace(0, 1)
        Xv = (Xv - mean) / std
        best_k = max(range(3, 32, 2), key=lambda k: f1_score(
            y[val], (KNeighborsClassifier(n_neighbors=k).fit(Xv.loc[fit], y[fit])
                     .predict_proba(Xv.loc[val])[:, 1] >= cutoff).astype(int)))
        knn = KNeighborsClassifier(n_neighbors=best_k).fit(Xv.loc[train], y[train])
        pred = (knn.predict_proba(Xv.loc[test])[:, 1] >= cutoff).astype(int)
        row = scores("German", var, y[test], pred)
        row.update({"k": best_k, "share_flagged": pred.mean()})
        rows.append(row)
    ranked = pd.DataFrame(rows).rename(columns={"model": "variable"}).sort_values("f1", ascending=False)
    ranked["flag_everyone_f1"] = 2 * p / (1 + p)
    ranked["beats_flag_everyone"] = ranked["f1"] > ranked["flag_everyone_f1"]
    ranked["sensitive"] = ranked["variable"].isin(SENSITIVE)
    return ranked


def zscore(s):
    return (s - s.mean()) / s.std()


def shared_frames():
    g = pd.read_csv(ROOT / "German_data_cleaned.csv")
    t = pd.read_csv(ROOT / "Taiwan_data_cleaned_original_schema.csv")
    h = pd.read_csv(ROOT / "hmeq_clean.csv")
    german = pd.DataFrame({
        "bad": g["bad_credit"],
        "late_payment": (g["credit_history"] == "delay in paying off in the past").astype(int),
        "amount": zscore(g["Credit_amount"]),
        "debt_burden": zscore(g["installment_rate"]),
        "age": g["age"],
        "years_at_job": g["employment"].map({"unemployed": 0, "< 1 year": 1, "1 to < 4 years": 2,
                                             "4 to < 7 years": 3, ">= 7 years": 4})})
    taiwan = pd.DataFrame({
        "bad": (t["Default"] == "Yes").astype(int),
        "late_payment": (t["PAY_1"] >= 1).astype(int),
        "amount": zscore(t["Limit"]),
        "debt_burden": zscore(t["BILL_AMT1"] / t["Limit"]),
        "age": t["Age"]})
    hmeq = pd.DataFrame({
        "bad": h["BAD"],
        "late_payment": (h["DELINQ"] >= 1).astype(int),
        "amount": zscore(h["LOAN"]),
        "debt_burden": zscore(h["DEBTINC"]),
        "years_at_job": pd.cut(h["YOJ"], [-1, 0.99, 3.99, 6.99, 99], labels=[1, 2, 3, 4]).astype(int)})
    return german, {"Taiwan": taiwan, "HMEQ": hmeq}


def shared_variable_models():
    german, others = shared_frames()
    train, test = train_test_split(german, test_size=0.3, random_state=42)
    fit, val = train_test_split(train, test_size=0.2, random_state=21)
    cutoff = train["bad"].mean()
    together, alone = [], []

    def evaluate(cols, model, label, out, other):
        mean, std = train[cols].mean(), train[cols].std()
        for tested_on, df in (("German", test), (other, others[other])):
            prob = model.predict_proba((df[cols] - mean) / std)[:, 1]
            row = scores(tested_on, label, df["bad"], (prob >= cutoff).astype(int))
            p = df["bad"].mean()
            row.update({"trained_on": "German", "variables": ", ".join(cols),
                        "flag_everyone_f1": 2 * p / (1 + p), "share_flagged": (prob >= cutoff).mean()})
            out.append(row)

    for other, df in others.items():
        cols = [c for c in df.columns if c != "bad"]
        mean, std = train[cols].mean(), train[cols].std()
        logit = LogisticRegression().fit((train[cols] - mean) / std, train["bad"])
        evaluate(cols, logit, "Logistic regression", together, other)
        best_k = max(range(3, 32, 2), key=lambda k: f1_score(
            val["bad"], KNeighborsClassifier(n_neighbors=k).fit((fit[cols] - mean) / std, fit["bad"])
            .predict((val[cols] - mean) / std)))
        knn = KNeighborsClassifier(n_neighbors=best_k).fit((train[cols] - mean) / std, train["bad"])
        evaluate(cols, knn, f"KNN (k={best_k})", together, other)
        for col in cols:
            m, s = train[col].mean(), train[col].std()
            one = LogisticRegression().fit((train[[col]] - m) / s, train["bad"])
            evaluate([col], one, "Logistic regression", alone, other)
    alone = pd.DataFrame(alone).drop_duplicates(subset=["dataset", "variables"])
    return pd.DataFrame(together), alone


def weighted_average(alone):
    df = alone.assign(n=alone[["TN", "FP", "FN", "TP"]].sum(axis=1))
    rows = []
    for var, g in df.groupby("variables"):
        w = g["n"] / g["n"].sum()
        rows.append({"variable": var,
                     "datasets": ", ".join(g["dataset"]),
                     "people_tested": g["n"].sum(),
                     "weighted_f1": (g["f1"] * w).sum(),
                     "weighted_flag_everyone_f1": (g["flag_everyone_f1"] * w).sum(),
                     "simple_average_f1": g["f1"].mean()})
    out = pd.DataFrame(rows)
    out["beats_flag_everyone"] = out["weighted_f1"] > out["weighted_flag_everyone_f1"]
    return out.sort_values("weighted_f1", ascending=False)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    rows, top = run()
    print("German: top 5 traits")
    print(top.head(5).to_string(index=False))
    metrics = pd.DataFrame(rows)
    print()
    print(metrics.round(3).to_string(index=False))
    metrics.to_csv(OUT / "metrics.csv", index=False)
    top.to_csv(OUT / "top_traits.csv", index=False)

    ranked = rank_single_variables()
    print("\nOne variable at a time (cutoff = training bad rate), ranked by F1:")
    print(ranked[["variable", "f1", "accuracy", "precision", "recall", "share_flagged",
                  "beats_flag_everyone", "sensitive"]].round(3).to_string(index=False))
    print(f"Flag everyone bad scores F1 {ranked['flag_everyone_f1'].iloc[0]:.3f}")
    ranked.to_csv(OUT / "single_variable_f1.csv", index=False)

    knn_ranked = rank_single_variables_knn()
    print("\nOne variable at a time with KNN (cutoff = training bad rate), ranked by F1:")
    print(knn_ranked[["variable", "k", "f1", "accuracy", "precision", "recall", "share_flagged",
                      "beats_flag_everyone", "sensitive"]].round(3).to_string(index=False))
    knn_ranked.to_csv(OUT / "single_variable_knn_f1.csv", index=False)

    together, alone = shared_variable_models()
    cols = ["trained_on", "dataset", "model", "variables", "f1", "accuracy", "precision", "recall",
            "flag_everyone_f1", "always_good_accuracy", "share_flagged"]
    print("\nTrained on German with shared variables only (cutoff = German training bad rate):")
    print(together[cols].round(3).to_string(index=False))
    print("\nOne shared variable at a time, trained on German:")
    print(alone[cols].sort_values(["dataset", "f1"], ascending=[True, False]).round(3).to_string(index=False))
    together.to_csv(OUT / "shared_variables_models.csv", index=False)
    alone.to_csv(OUT / "shared_variables_single.csv", index=False)

    weighted = weighted_average(alone)
    print("\nWeighted average F1 per shared variable (weight = people tested in each dataset):")
    print(weighted.round(3).to_string(index=False))
    weighted.to_csv(OUT / "shared_variables_weighted.csv", index=False)
