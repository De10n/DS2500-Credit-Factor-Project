#clean
import pandas as pd

cols = ["checking", "duration(months)", "credit_history", "purpose", "Credit_amount", "savings/bonds",
        "employment", "installment_rate", "personal_status", "other_debtors",
        "residence_since", "property", "age", "other_installments", "housing",
        "existing_credits", "job", "liable_people", "telephone", "foreign_worker", "target"]

df = pd.read_csv("German data.csv", sep=" ", header=None, names=cols)

# project rule: 1 = bad outcome (raw target is 1 = good, 2 = bad)
df["bad_credit"] = (df.pop("target") == 2).astype(int)

df_cleaned = df.drop_duplicates().reset_index(drop=True)

df_cleaned.to_csv("German_data_cleaned_original_schema.csv", index=False)
