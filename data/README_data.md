# Datasets

## 1. Employee Performance Dataset (Linear)

Used for the linear CCA experiments.

- **Shape:** 1000 rows × 9 columns
- **Input features (X):** `PsychTest1`, `PsychTest2`, `YrsEdu`, `IQ`, `HrsTrn`, `HrsWrk`
- **Output features (Y):** `ClientSat`, `SuperSat`, `ProjCompl`
- **Download:**
  ```
  https://articledatas3.s3.eu-central-1.amazonaws.com/canonicalcorrelationanalysisdata.csv
  ```
- **Local filename:** `CanonicalCorrelationAnalysisData.csv`

To download automatically in the notebook:
```python
import urllib.request
url = "https://articledatas3.s3.eu-central-1.amazonaws.com/canonicalcorrelationanalysisdata.csv"
urllib.request.urlretrieve(url, "data/CanonicalCorrelationAnalysisData.csv")
```

---

## 2. Uber Stock Prediction Dataset (Non-linear)

Used for the non-linear KCCA experiments and kernel comparison.

- **Shape:** 725 rows × 7 columns
- **Source:** [Kaggle](https://www.kaggle.com/datasets) — search "Uber stock price"
- **Local filename:** `uber_stock.csv`

Place the downloaded file at `data/uber_stock.csv`.

---

## Note on `.gitignore`

Raw CSV files are excluded from version control by `.gitignore`. Always download them fresh using the links above or by running the notebook's data-loading cells.
