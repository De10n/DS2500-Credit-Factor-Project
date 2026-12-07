"""Logistic regression + KNN on the German credit data.

70/30 train/test split, z-score scaling with the training mean and std,
logistic regression (ranks the traits) and KNN (k picked on a validation set).
Rule: 1 = bad borrower. Sensitive columns are never used to predict.
Writes results/metrics.csv and results/top_traits.csv.
"""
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
        df = df.drop(columns=SENSITIVE)  # sensitive: never in the prediction models
    # employment has a real order, so it becomes a number; the rest get dummies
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


def run(name="German"):
    X, y = load_german()
    X = pd.get_dummies(X, drop_first=True, dtype=int, prefix_sep="=")
    assert not X.isna().any().any(), f"{name} has blanks"

    # 70/30 split, then z-score with the TRAINING mean and std only
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    mean, std = X_train.mean(), X_train.std().replace(0, 1)
    X_train, X_test = (X_train - mean) / std, (X_test - mean) / std

    # logistic regression
    logit = LogisticRegression(max_iter=1000).fit(X_train, y_train)
    rows = [scores(name, "Logistic regression", y_test, logit.predict(X_test))]

    # KNN: pick k by F1 on a validation set cut from the training data
    X_fit, X_val, y_fit, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=21)
    best_k = max(range(3, 32, 2), key=lambda k: f1_score(
        y_val, KNeighborsClassifier(n_neighbors=k).fit(X_fit, y_fit).predict(X_val)))
    knn = KNeighborsClassifier(n_neighbors=best_k).fit(X_train, y_train)
    rows.append(scores(name, f"KNN (k={best_k})", y_test, knn.predict(X_test)))

    # trait ranking: each dummy goes back to its original variable (biggest |coef| wins)
    coefs = pd.DataFrame({"column": X.columns, "coef": logit.coef_[0]})
    coefs["variable"] = coefs["column"].str.split("=").str[0]
    coefs["size"] = coefs["coef"].abs()
    top = coefs.loc[coefs.groupby("variable")["size"].idxmax()].sort_values("size", ascending=False)
    top["raises_risk"] = top["coef"] > 0
    top.insert(0, "dataset", name)
    return rows, top[["dataset", "variable", "column", "coef", "raises_risk"]]


def rank_single_variables():
    """One logistic regression per variable, ranked by test F1 on the same 70/30 split.

    The cutoff is the training bad rate (about 0.30): at 0.5 a one-variable model
    almost never says "bad", so every F1 would be 0. A variable only helps if its F1
    beats "flag everyone bad", which scores F1 = 2p / (1 + p) with p = test bad rate.
    """
    X, y = load_german(keep_sensitive=True)  # all 20: sensitive ones are ranked, not used to predict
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
