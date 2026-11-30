#clean
import pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
from eda import DatasetStats

def clean_taiwan_data (
    filepath: str = str(ROOT / "Taiwan data.csv")
):
    df = pd.read_csv(filepath, header = 1)
    df = df.rename(
        columns={
            "LIMIT_BAL": "Limit",
            "SEX": "Sex",
            "EDUCATION": "Education",
            "MARRIAGE": "Marriage",
            "AGE": "Age",
            "PAY_0": "PAY_1",
            "default payment next month": "Default" 
        }
    )
    df = df.astype(int)

    feature_cols = [c for c in df.columns if c != 'ID']
    df = df.drop_duplicates(subset=feature_cols).reset_index(drop=True)
    df = df.drop(columns=["ID"])
    
    sex_map = {
        1: "Male",
        2: "Female",
    }

    education_map = {
        1: "Graduate School",
        2: "University",
        3: "High School",
        0: "Other",
        4: "Other",
        5: "Other",
        6: "Other",
    }

    marriage_map = {
        1: "Married",
        2: "Single",
        0: "Other",
        3: "Other",
    }

    default_map = {
        0: "No",
        1: "Yes",
    }

    df["Sex"] = df["Sex"].map(sex_map)
    df["Education"] = df["Education"].map(education_map)
    df["Marriage"] = df["Marriage"].map(marriage_map)
    df["Default"] = df["Default"].map(default_map)

    df.to_csv(ROOT / "Taiwan_data_cleaned_original_schema.csv", index=False)
    return df

if __name__ == "__main__":
    df_cleaned = clean_taiwan_data()
    stats = DatasetStats(df_cleaned)
    print(stats.summary().round(2))
