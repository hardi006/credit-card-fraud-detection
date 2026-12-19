# Credit Card Fraud Detection

**Hardik Prajapati** · Data analysis portfolio · Python, SQL, pandas, scikit-learn and imbalanced-learn

[Project brief (1 page)](docs/Project_Brief.pdf) · [Case study (2 pages)](docs/Credit_Card_Fraud_Case_Study.pdf) · [Executed notebook](Credit_Card_Fraud_Detection.ipynb) · [SQL analysis](sql/review_capacity.sql)

**Can analysts catch more fraud without reviewing more alerts?** In the final 12 hours of this dataset, logistic regression with SMOTE caught **85 of 115 frauds**, compared with **74** without resampling. Both versions sent 139 alerts. Their cutoffs were chosen independently on earlier data, so the matching alert counts were a coincidence.

Only 492 of 284,807 transactions were fraudulent. Approving every payment would achieve 99.83% accuracy while missing every fraud. I measured precision, recall, F1, missed amounts and the size of the review queue.

## How many alerts are worth reviewing?

![Validation results for Extra Trees. At 85 reviews, 75 frauds and 10 false alerts. At 120 reviews, 83 frauds and 37 false alerts. At 150 reviews, 83 frauds and 67 false alerts.](docs/review_capacity.png)

In validation, the 35 reviews after the first 85 added **8 frauds and 27 false alerts**. The next 30 added only false alerts. Before increasing staffing, I would test both the 85- and 120-review limits on more dates and compare the value of missed fraud with the cost of each review.

- **Explore the trade-off** by downloading [the offline dashboard](outputs/Review_Queue.html) and opening it in a browser. Adjust the slider to compare review limits.
- **Reproduce the capacity table** with `python capacity.py`. It runs [a SQLite query](sql/review_capacity.sql) on [aggregate validation counts](outputs/validation_queue.csv) using only the Python standard library. No model training or download is needed.
- **Inspect the [five scenarios](outputs/review_capacity.csv)** or edit the budgets in the SQL query. The query uses `ROW_NUMBER()` to select the largest complete queue within each limit and `LAG()` to measure what the next group of reviews adds. Tied scores stay together.

## Test results

The test window has 92,576 transactions, including 115 frauds. All rows below use cutoffs selected on validation data before test scoring.

| Model | Sampling | Precision | Recall | F1 | Alerts | Fraud found | False alerts | Fraud missed |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression | Original | 53.2% | 64.3% | 0.583 | 139 | 74 | 65 | 41 |
| Logistic regression | Random under-sampling | 98.1% | 45.2% | 0.619 | 53 | 52 | 1 | 63 |
| Logistic regression | SMOTE | 61.2% | 73.9% | 0.669 | 139 | 85 | 54 | 30 |
| **Extra Trees** | **Original** | **100.0%** | **60.0%** | **0.750** | **69** | **69** | **0** | **46** |
| Extra Trees | Random under-sampling | 92.0% | 60.0% | 0.726 | 75 | 69 | 6 | 46 |
| Extra Trees | SMOTE | 75.4% | 74.8% | 0.751 | 114 | 86 | 28 | 29 |

**Extra Trees on the original training data** achieved the highest validation F1 (0.829). Its cutoff of 0.6165277778 stayed fixed for testing. Its 69 test alerts were all correct, but its 46 missed frauds accounted for 61.4% of the total fraudulent amount. A short period with zero false alerts does not imply perfect precision in future use. The SMOTE version traded 28 false alerts for 17 additional detected frauds. A fresh time window would be needed to validate any change in model or policy.

![Test confusion matrix for the validation winner](outputs/confusion_matrix.png)

## Reproduce the analysis

Use Python 3.12. Download and extract the repository or clone it. Open a terminal in the project root and create a virtual environment.

```bash
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on macOS or Linux, or `.venv\Scripts\activate.bat` in Windows Command Prompt. In Windows PowerShell use `.\.venv\Scripts\Activate.ps1`.

```bash
python -m pip install -r requirements.txt
python fraud.py
python explore.py
python capacity.py
python -m unittest discover -s tests -v
```

The first run downloads the public CSV (about 151 MB) and verifies its SHA-256 checksum. Later runs use the local copy. No Kaggle account is needed. If internet access is unavailable, copy the [exact CSV](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv) to `data/creditcard.csv` before running. The repository includes only aggregate tables and figures. The raw CSV stays local.

To use a local Jupyter environment, install the additional interface after the requirements.

```bash
python -m pip install jupyterlab
python -m jupyter lab Credit_Card_Fraud_Detection.ipynb
```

The script and notebook each rebuild the statistical outputs. Run `python explore.py` afterward to refresh the offline explorer. The two PDFs summarise the reference run.

## Analysis design

| Window | Elapsed time | Transactions | Frauds | Fraud rate | Use |
|---|---|---:|---:|---:|---|
| Train | First 24 hours | 144,786 | 281 | 0.194% | Fit transformations, samplers and models |
| Validation | Hours 24 to 36 | 47,445 | 96 | 0.202% | Select the model and threshold |
| Test | Hours 36 to 48 | 92,576 | 115 | 0.124% | Evaluate fixed decision rules |

1. **Audit the data** and check the schema, label counts, missing values, repeated rows and time boundaries. Retain records with identical fields because no transaction IDs are available. A separate check counting exact test repeats once changes F1 from 0.750 to 0.747.
2. **Prepare features** using V1 through V28 plus log(1 + Amount). Keep elapsed time solely for splitting. Fit the standardization on training observations.
3. **Compare sampling strategies** by giving each classifier one original-data baseline and two sampled variants. Random under-sampling removes legitimate training examples. SMOTE constructs new fraud examples between nearby minority observations. Both methods target a fraud-to-legitimate ratio of 1 to 20. Random seed 42 is used throughout.
4. **Select a model** and choose each cutoff by maximizing minority-class F1. Within a model, break ties by precision and then a higher cutoff. Across models, use F1, precision, average precision and alphabetical name in order. Leave validation and test distributions unchanged.
5. **Evaluate** with precision, recall, F1, average precision, confusion counts and alert volume. Keep default 0.50 cutoffs for context. Average precision summarizes ranking across thresholds. Accuracy alone would reward an all-legitimate rule with 99.827% across the full sample despite zero fraud detections.

![Validation precision-recall curves and queue trade-off](outputs/precision_recall.png)

## Output guide

| Output in `outputs/` | What it contains |
|---|---|
| `split_audit.csv` | Period counts, prevalence and repeated rows |
| `training_amount_summary.csv`, `training_amount_bands.csv` | Descriptive statistics for training amounts, band counts and rates |
| `validation_metrics.csv`, `test_metrics.csv` | Six models, each with default and validation-tuned cutoffs |
| `validation_queue.csv` | Review volume and outcomes at each distinct validation score of the selected model |
| `review_capacity.csv` | SQL comparison of five review budgets on validation data |
| `test_outcomes.csv`, `test_repeats.csv` | Error amounts and sensitivity to exact repeats |
| `selection.json` | Selected cutoff, versions, source and checksum |
| `*.png`, `Review_Queue.html` | Figures and an offline interactive explorer |

## What to investigate next

The source covers two days in September 2013. The anonymized components and absence of cardholder IDs limit interpretation and customer-level checks. Treat scores as rankings. A score is not a calibrated probability, particularly after resampling. Transaction amounts alone do not establish loss or savings. With more history, agree on review capacity, false-alert costs and a recall target, then test the policy on successive future periods.

## Data and references

- [ULB Machine Learning Group and Worldline, Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- [TensorFlow tutorial and public data mirror](https://www.tensorflow.org/tutorials/structured_data/imbalanced_data)
- [imbalanced-learn guidance on leakage](https://imbalanced-learn.org/stable/common_pitfalls.html) and [SMOTE](https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTE.html)
- [scikit-learn decision threshold tuning](https://scikit-learn.org/stable/modules/classification_threshold.html)
