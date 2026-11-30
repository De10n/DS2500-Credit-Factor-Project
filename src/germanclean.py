#clean
import pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent

cols = ["checking", "duration(months)", "credit_history", "purpose", "Credit_amount", "savings/bonds",
        "employment", "installment_rate", "personal_status", "other_debtors",
        "residence_since", "property", "age", "other_installments", "housing",
        "existing_credits", "job", "liable_people", "telephone", "foreign_worker", "target"]

df = pd.read_csv(ROOT / "German data.csv", sep=" ", header=None, names=cols)

# project rule: 1 = bad outcome (raw target is 1 = good, 2 = bad)
df["bad_credit"] = (df.pop("target") == 2).astype(int)

# replace the A-codes with their meaning (from german.doc)
labels = {
    "checking": {"A11": "< 0 DM", "A12": "0 to < 200 DM",
                 "A13": ">= 200 DM / salary assignments for at least 1 year",
                 "A14": "no checking account"},
    "credit_history": {"A30": "no credits taken / all credits paid back duly",
                       "A31": "all credits at this bank paid back duly",
                       "A32": "existing credits paid back duly till now",
                       "A33": "delay in paying off in the past",
                       "A34": "critical account / other credits existing (not at this bank)"},
    "purpose": {"A40": "car (new)", "A41": "car (used)", "A42": "furniture/equipment",
                "A43": "radio/television", "A44": "domestic appliances", "A45": "repairs",
                "A46": "education", "A47": "vacation", "A48": "retraining",
                "A49": "business", "A410": "others"},
    "savings/bonds": {"A61": "< 100 DM", "A62": "100 to < 500 DM", "A63": "500 to < 1000 DM",
                      "A64": ">= 1000 DM", "A65": "unknown / no savings account"},
    "employment": {"A71": "unemployed", "A72": "< 1 year", "A73": "1 to < 4 years",
                   "A74": "4 to < 7 years", "A75": ">= 7 years"},
    "personal_status": {"A91": "male: divorced/separated",
                        "A92": "female: divorced/separated/married",
                        "A93": "male: single", "A94": "male: married/widowed",
                        "A95": "female: single"},
    "other_debtors": {"A101": "none", "A102": "co-applicant", "A103": "guarantor"},
    "property": {"A121": "real estate",
                 "A122": "building society savings agreement / life insurance",
                 "A123": "car or other", "A124": "unknown / no property"},
    "other_installments": {"A141": "bank", "A142": "stores", "A143": "none"},
    "housing": {"A151": "rent", "A152": "own", "A153": "for free"},
    "job": {"A171": "unemployed / unskilled and non-resident", "A172": "unskilled and resident",
            "A173": "skilled employee / official",
            "A174": "management / self-employed / highly qualified employee / officer"},
    "telephone": {"A191": "none", "A192": "yes, registered under the customer's name"},
    "foreign_worker": {"A201": "yes", "A202": "no"},
}
for col, m in labels.items():
    df[col] = df[col].map(m)

df_cleaned = df.drop_duplicates().reset_index(drop=True)

assert not df_cleaned.isna().any().any()   # every code was found in the labels

df_cleaned.to_csv(ROOT / "German_data_cleaned.csv", index=False)
