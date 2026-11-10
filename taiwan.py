#clean
import pandas as pd

df = pd.read_csv("Taiwan data.csv", header = 1)
df = df.astype(int)

df["EDUCATION"] = df["EDUCATION"].replace({0:4, 5:4, 6:4})
df["MARRIAGE"] = df["MARRIAGE"].replace({0:3})

feature_cols = [c for c in df.columns if c != 'ID']
df_cleaned = df.drop_duplicates(subset=feature_cols).reset_index(drop=True)

df_cleaned.to_csv("Taiwan_data_cleaned_original_schema.csv", index=False)
