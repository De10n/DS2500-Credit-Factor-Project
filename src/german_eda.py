"""EDA for the German credit data: descriptive statistics table from eda.py."""
import pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
from eda import DatasetStats

df = pd.read_csv(ROOT / "German_data_cleaned.csv")

stats = DatasetStats(df)
print(stats.summary().round(2))
