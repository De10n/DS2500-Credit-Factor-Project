"""Clean hmeq.csv -> hmeq_clean.csv (the original file is only read, never written)."""
import pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent

SRC, DST = ROOT / "hmeq.csv", ROOT / "hmeq_clean.csv"
CAT_COLS = ["REASON", "JOB"]
COUNT_COLS = ["DEROG", "DELINQ", "NINQ", "CLNO"]          # should be whole numbers
CAP_COLS = ["LOAN", "MORTDUE", "VALUE", "CLAGE", "DEBTINC"]  # heavy right tails
CAP_Q = 0.99
MAX_MISSING_FRAC = 0.8   # drop rows missing >80% of the 11 predictors (>= 9 of 11)

df = pd.read_csv(SRC)
rows_before = len(df)
missing_before = int(df.isna().sum().sum())
predictors = [c for c in df.columns if c != "BAD"]

# 1. Formatting: trim whitespace / normalise empty strings in text columns
for c in CAT_COLS:
    df[c] = df[c].astype("string").str.strip().replace("", pd.NA)

# 2. Exact duplicates
dups = int(df.duplicated().sum())
df = df.drop_duplicates()

# 3. Rows with almost no information: dropped rather than imputed wholesale
too_empty = df[predictors].isna().mean(axis=1) > MAX_MISSING_FRAC
dropped_empty = int(too_empty.sum())
df = df[~too_empty].copy()

# 4. Missing-value indicators BEFORE imputing (missingness itself is predictive;
#    e.g. BAD rate is ~62% when DEBTINC is missing vs ~9% when present)
filled = {}
for c in df.columns:
    # REASON/JOB skipped: their "Unknown" category already encodes missingness (a flag would duplicate it)
    if c not in CAT_COLS and df[c].isna().any():
        df[f"{c}_MISSING"] = df[c].isna().astype(int)

# 5. Outliers: winsorise upper tail at the 99th percentile (keeps the rows)
capped = {}
for c in CAP_COLS:
    cap = df[c].quantile(CAP_Q)
    capped[c] = int((df[c] > cap).sum())
    df[c] = df[c].clip(upper=cap)

# 6. Impute
for c in CAT_COLS:
    n = int(df[c].isna().sum())
    df[c] = df[c].fillna("Unknown")      # missing is its own category
    filled[c] = (n, "'Unknown'")
for c in df.columns:
    if c in CAT_COLS or c.endswith("_MISSING") or df[c].isna().sum() == 0:
        continue
    med = df[c].median()                  # median: robust to the skew/outliers
    filled[c] = (int(df[c].isna().sum()), f"median={med:.4g}")
    df[c] = df[c].fillna(med)

# 7. Data types
for c in ["BAD", "LOAN", "MORTDUE", "VALUE"] + COUNT_COLS:
    df[c] = df[c].round().astype("int64")
for c in CAT_COLS:
    df[c] = df[c].astype("category")

df.to_csv(DST, index=False)

# ---- summary ----
print("=== Cleaning summary ===")
print(f"Rows before: {rows_before}   after: {len(df)}")
print(f"Duplicate rows removed: {dups}")
print(f"Rows dropped for being >{MAX_MISSING_FRAC:.0%} empty: {dropped_empty}")
print(f"Missing cells before: {missing_before}   after: {int(df.isna().sum().sum())}")
print("Imputed (count, value used):")
for c, (n, how) in filled.items():
    print(f"  {c:8s} {n:5d}  {how}")
print("Values capped at 99th percentile:", capped)
print(f"Columns: {df.shape[1]} (added {df.shape[1]-13} *_MISSING flags)")
print(f"Saved to {DST}")
