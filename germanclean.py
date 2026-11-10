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


# combine with the codebook: add a <column>_desc column right after each coded column
codebook = pd.read_csv("German_codebook.csv")
df_described = df_cleaned.copy()
for col in codebook["column"].unique():
    lookup = codebook[codebook["column"] == col].set_index("code")["description"]
    pos = df_described.columns.get_loc(col) + 1
    df_described.insert(pos, col + "_desc", df_described[col].map(lookup))

assert not df_described.filter(like="_desc").isna().any().any()   # every code has a description

df_described.to_csv("German_data_cleaned_with_descriptions.csv", index=False)
