"""EDA for the German credit data: descriptive statistics table from eda.py."""
import pandas as pd
from eda import DatasetStats

df = pd.read_csv("German_data_cleaned.csv")

stats = DatasetStats(df)
print(stats.summary().round(2))
