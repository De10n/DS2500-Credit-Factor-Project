"""EDA for the German credit data: descriptive statistics table from taiwan.py."""
import pandas as pd
from taiwan import DatasetStats

df = pd.read_csv("German_data_cleaned_original_schema.csv")

stats = DatasetStats(df)
print(stats.summary().round(2))
