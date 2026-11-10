import pandas as pd

cols = ["checking", "duration(months)", "credit_history", "purpose", "Credit_amount", "savings/bonds",
        "employment", "installment_rate", "personal_status", "other_debtors",
        "residence_since", "property", "age", "other_installments", "housing",
        "existing_credits", "job", "liable_people", "telephone", "foreign_worker", "target"]

df = pd.read_csv("German data.csv", sep=" ", header=None, names=cols)
df["bad_credit"] = (df.pop("target") == 2).astype(int)

df["sex"] = df["personal_status"].map(
    {"A91": "M", "A92": "F", "A93": "M", "A94": "M", "A95": "F"})

# replace A-codes with readable labels (from german.doc)
labels = {
    "checking": {"A11": "<0 DM", "A12": "0-200 DM", "A13": ">=200 DM", "A14": "no account"},
    "credit_history": 
        {"A30": "no credits/all paid", "A31": "all paid at this bank",
        "A32": "existing paid duly", "A33": "past delay",
        "A34": "critical/other credits"},
    "purpose": 
        {"A40": "car (new)", "A41": "car (used)", "A42": "furniture/equipment",
        "A43": "radio/TV", "A44": "domestic appliances", "A45": "repairs",
        "A46": "education", "A47": "vacation", "A48": "retraining",
        "A49": "business", "A410": "others"},
    "savings/bonds":
        {"A61": "<100 DM", "A62": "100-500 DM", "A63": "500-1000 DM",
        "A64": ">=1000 DM", "A65": "unknown/none"},
    "employment": 
        {"A71": "unemployed", "A72": "<1 yr", "A73": "1-4 yrs",
        "A74": "4-7 yrs", "A75": ">=7 yrs"},
    "personal_status": 
        {"A91": "male divorced/separated", "A92": "female divorced/separated/married",
        "A93": "male single", "A94": "male married/widowed", "A95": "female single"},
    "other_debtors": {"A101": "none", "A102": "co-applicant", "A103": "guarantor"},
    "property": 
        {"A121": "real estate", "A122": "savings/life insurance",
        "A123": "car/other", "A124": "unknown/none"},
    "other_installments": {"A141": "bank", "A142": "stores", "A143": "none"},
    "housing": {"A151": "rent", "A152": "own", "A153": "free"},
    "job": 
        {"A171": "unemployed/unskilled non-resident", "A172": "unskilled resident",
        "A173": "skilled", "A174": "management/highly qualified"},
    "telephone": {"A191": "none", "A192": "yes"},
    "foreign_worker": {"A201": "yes", "A202": "no"},
}
for col, m in labels.items():
    df[col] = df[col].map(m)

assert df.shape == (1000, 22) and not df.isna().any().any()
assert df["bad_credit"].sum() == 300          # 1 = bad outcome (project rule)

# sensitive columns: report how they relate to risk, never use as predictors
sens = ["sex", "personal_status", "foreign_worker"]
df[sens + ["bad_credit"]].to_csv("german_sensitive.csv", index=False)
df = df.drop(columns=sens)

# ordinal versions of ordered columns (checking/savings have unordered
# "no account"/"unknown" levels, so they stay categorical)
df["employment_ord"] = df["employment"].map({"unemployed": 0, "<1 yr": 1, "1-4 yrs": 2, "4-7 yrs": 3, ">=7 yrs": 4})
df["job_ord"] = df["job"].map({"unemployed/unskilled non-resident": 0, "unskilled resident": 1,
                               "skilled": 2, "management/highly qualified": 3})
df.to_csv("german_clean.csv", index=False)

# shared stratified split: everyone loads these two files, nobody re-splits
from sklearn.model_selection import train_test_split
tr, te = train_test_split(df, test_size=0.2, stratify=df["bad_credit"], random_state=42)
tr.to_csv("german_train.csv", index=False)
te.to_csv("german_test.csv", index=False)

if __name__ == "__main__":
    print(df.shape, tr.shape, te.shape, df["bad_credit"].mean(), tr["bad_credit"].mean(), te["bad_credit"].mean())
