#clean
import pandas as pd
import numpy as np

df = pd.read_csv("Taiwan data.csv", header = 1)
df = df.astype(int)

df["EDUCATION"] = df["EDUCATION"].replace({0:4, 5:4, 6:4})
df["MARRIAGE"] = df["MARRIAGE"].replace({0:3})

feature_cols = [c for c in df.columns if c != 'ID']
df_cleaned = df.drop_duplicates(subset=feature_cols).reset_index(drop=True)

df_cleaned.to_csv("Taiwan_data_cleaned_original_schema.csv", index=False)


class DatasetStats:
    """Calculates descriptive and distribution statsitics"""

    def __init__ (self, data: pd.DataFrame):
        self.data = data.copy()

    def mean(self, column: str):
        return float(self.data[column].mean())
    
    def median(self, column: str):
        return float(self.data[column].median())
    
    def mode(self, column: str):
        return self.data[column].mode().tolist()
    
    def variance(self, column: str, ddof: int = 1):
        return float(self.data[column].var(ddof=ddof))
    
    def std_dev(self, column: str, ddof: int = 1):
        return float(self.data[column].std(ddof=ddof))
    
    def quantiles (
        self, column: str, q_list: list[float] = [0.25, 0.5, 0.75]
    ):
        return self.data[column].quantile(q_list).to_dict()
    
    def iqr(self, column: str):
        q75, q25 = np.percentile(self.data[column].dropna(), [75, 25])
        return float(q75 - q25)
    
    def skewness(self, column: str):
        return float(self.data[column].skew())
    
    def detect_outliers_iqr(self, column: str):
        threshold = 1.5
        iqr_val = self.iqr(column)
        lower_bound = q25 - (threshold * iqr_val)
        higher_bound = q75 + (threshold * iqr_val)
        return self.data[
            (self.data[column] < lower_bound) | (self.data[column] > upper_bound)
        ]
    
    def summary(self, columns: list[str] | None = None):
        target_cols = (
            columns if columns else self.data.select_dtypes(include=[np.number]).columns
        )
        records = []
        for col in target_cols:
            records.append({
                "Feature": col,
                "Count": int(self.data[col].count()),
                "Mean": self.mean(col),
                "Std Dev": self.std_dev(col),
                "Median": self.median(col),
                "IQR": self.iqr(col),
                "Skew": self.skewness(col)
            })
        return pd.DataFrame(records).set_index("Feature")
    
    def correlation_matrix(self, columns: list[str] | None=None):
        subset = self.data[columns] if columns else self.data
        return subset.corr()
    