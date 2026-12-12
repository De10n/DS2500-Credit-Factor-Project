# Identifying Bad Credit Risk Across Datasets (DS 2500)

Alina Hussain, Justin Sheng, Lucy Cheng, Nicholas Antonius

Which traits on a loan application predict that a borrower won't pay it back, and do those warning signs hold up across three lenders? We train logistic regression and k-nearest neighbors on the German Credit data, test on held-out German applicants, then test the German-trained models on the Taiwan and HMEQ data using the traits all three share.

## Requirements

Python 3.10+ with pandas, numpy, scikit-learn and matplotlib:

```
pip install pandas numpy scikit-learn matplotlib
```

## Data note

To keep the submission small, each cleaned file (`German_data_cleaned.csv`, `Taiwan_data_cleaned_original_schema.csv`, `hmeq_clean.csv`) holds only its first 1,000 rows, in the same format as the full file. German Credit has exactly 1,000 applicants, so it is complete. Taiwan (29,965 rows after cleaning) and HMEQ (5,947 rows after cleaning) are cut.

The results in `results/` and the numbers in our report and slides come from the full cleaned data. All code runs without errors on the 1,000-row files. The German results come out the same, but the Taiwan and HMEQ scores shift because the sample is smaller. Debt burden is still the only shared trait that beats flagging everyone.

## How to run

Run from the `src` folder. To use the submitted 1,000-row files, start here:

```
cd src
python german_eda.py
python hmeq_stats.py
python model.py
python plot.py
python figures.py
```

To rebuild the full cleaned files from the raw data first, run these before the commands above. They overwrite the 1,000-row files:

```
python germanclean.py
python taiwan.py
python hmeqclean.py
```

## Files

| File | What it does | Output |
|---|---|---|
| `German data.csv`, `Taiwan data.csv`, `hmeq.csv` | Raw data | |
| `src/germanclean.py` | Decodes the German A-codes, sets 1 = bad | `German_data_cleaned.csv` |
| `src/taiwan.py` | Renames and decodes the Taiwan columns, drops duplicates | `Taiwan_data_cleaned_original_schema.csv` |
| `src/hmeqclean.py` | Drops near-empty rows, adds missing flags, caps outliers, fills blanks | `hmeq_clean.csv` |
| `src/eda.py` | `DatasetStats` class for summary statistics | |
| `src/german_eda.py`, `src/hmeq_stats.py` | Print summary statistics | |
| `src/model.py` | Logistic regression and KNN on German (70/30 split), one-trait rankings, German-trained models tested on Taiwan and HMEQ | `results/*.csv` |
| `src/plot.py` | One-page model overview | `results/model_overview.png` |
| `src/figures.py` | Report figures 1 to 14 and the numbers behind them | `results/figures/*.png` |

## Data sources

1. Hofmann, H. (1994). Statlog (German Credit Data) [Dataset]. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data (DOI 10.24432/C5NC77)
2. Yeh, I-C. (2016). Default of Credit Card Clients [Dataset]. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients (DOI 10.24432/C55S3H)
3. Yeh, I-C., & Lien, C. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. Expert Systems with Applications, 36(2). https://doi.org/10.1016/j.eswa.2007.12.020
4. Baesens, B., Roesch, D., & Scheule, H. (2016). Credit Risk Analytics: Measurement Techniques, Applications, and Examples in SAS. Wiley. Home Equity Loans (HMEQ) dataset from https://www.creditriskanalytics.net/datasets-private2.html
