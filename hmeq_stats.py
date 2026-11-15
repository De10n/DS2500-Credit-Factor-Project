# DS2500
import pandas as pd
# from eda import DatasetStats   # swap in once we know its interface

df = pd.read_csv("hmeq_clean.csv")   # use "hmeq.csv" for the raw version
numeric = df.select_dtypes("number")

summary = pd.DataFrame({
    "mean": numeric.mean(),
    "median": numeric.median(),
    "mode": numeric.mode().iloc[0],   # mode() can return ties; this keeps the first
})

print(summary.round(2).to_string())