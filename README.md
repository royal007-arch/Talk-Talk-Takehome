# Customer Churn Prediction — UK Telecoms LTD

## What this is

This is my submission for the Data Science technical assessment. The task was to build something that helps the retention team decide which customers to call — specifically, to predict which customers are likely to place a cease so the team can reach out before that happens.

---

## Repo structure

```
.
├── Code.ipynb                  # main notebook — all analysis and modelling
├── cease.csv                   # cease records (provided)
├── calls.csv                   # call centre history (provided)
├── customer_info.parquet       # customer contract data (provided)
├── usage.parquet               # broadband usage data (provided)
├── retention_call_list.csv     # model output — customers ranked by churn probability
└── README.md
```

---

## How to run it

**Requirements:** Python 3.8+

Install dependencies:

```bash
pip install pandas numpy scikit-learn xgboost matplotlib pyarrow fastparquet
```

Open the notebook and run all cells top to bottom:

```bash
jupyter notebook Code.ipynb
```

The four data files need to be in the same directory as the notebook. The notebook will produce `retention_call_list.csv` in the same directory.

---

## The data

Four datasets, all joined on `unique_customer_identifier`:

| File | Records | What it contains |
|---|---|---|
| cease.csv | 146K | Who placed a cease, when, and why. This is the source of the churn label. |
| calls.csv | 628K | Every inbound call — type, talk time, hold time. |
| customer_info.parquet | 202K | Contract status, tenure, DD cancellations, technology type, sales channel. |
| usage.parquet | Large | Daily broadband upload and download per customer. |

For `customer_info`, the snapshot per customer is the most recent record (sorted by `datevalue`, last row per customer).

---

## Approach

**Label:** any customer in `cease.csv` is labelled 1 (churned). Everyone else is 0.

**Features:** 22 features built from all four datasets. The main ones:

- `tenure_days` — turned out to be the strongest single predictor
- `contract_dd_cancels`, `dd_cancel_60_day` — payment behaviour
- `ooc_days` — how long they have been out of contract
- `speed_gap` — contracted speed minus actual line speed (engineered)
- `recent_dd_cancel` — binary flag, cancelled DD in last 60 days (engineered)
- `loyalty_call_ratio` — what proportion of calls went to the Loyalty team (engineered)
- Contract status, technology, sales channel — one-hot encoded

**Preprocessing:** sklearn Pipeline. Median imputation for numeric nulls, StandardScaler for numeric features, OneHotEncoder for categoricals. `class_weight='balanced'` on both models to handle the class imbalance (64.6% of customers in this dataset have ceased).

**Models trained:** Random Forest and Logistic Regression. Random Forest selected as final model.

**Train/test split:** 75/25 stratified random split.

---

## Results

| Model | Accuracy | Precision | Recall | F1 | AUC-ROC |
|---|---|---|---|---|---|
| Random Forest | 82.4% | 33.0% | 30.5% | 0.317 | 0.781 |
| Logistic Regression | 81.9% | 28.5% | 23.3% | 0.256 | 0.697 |

**Confusion matrix (Random Forest, test set — 50,696 customers):**

|  | Predicted: No Cease | Predicted: Cease |
|---|---|---|
| Actual: No Cease | 39,678 | 4,211 |
| Actual: Cease | 4,733 | 2,074 |

**On precision:** the 64.6% base cease rate is unusually high — most customers in the dataset are churners, so the model predicts cease broadly and precision on the minority (no-cease) class comes out lower than you would see on a more balanced dataset. In production I would tune the decision threshold to match however many customers the retention team can actually contact in a given period.

**Cumulative gains:** calling the top 30% of ranked customers captures roughly 70% of all churners.

---

## Output

`retention_call_list.csv` — all customers scored and sorted by `cease_probability` descending, with their `risk_band`, `contract_status`, `technology`, `tenure_days`, and `total_calls`. The retention team can take the top N rows depending on capacity.

Top of the list looks like this:

| cease_probability | risk_band | contract_status | tenure_days |
|---|---|---|---|
| 0.995 | Very High Risk | 06 OOC | 1119 |
| 0.994 | Very High Risk | 05 Newly OOC | 592 |
| 0.994 | Very High Risk | 02 In Contract | 383 |

---

## What I would do with more time

- **Temporal split for validation** — the current 75/25 random split doesn't respect the time ordering of the data. A proper validation would train on earlier months and test on later ones to avoid any leakage from future cease events appearing in the training features.
- **Windowed call features** — rolling 30/60/90 day call counts rather than all-time aggregates. Recency matters and this would likely improve the model.
- **SHAP values** — per-customer explanations of why the model scored them high, which would help the retention team tailor the conversation.
- **Threshold tuning** — set the classification threshold based on the team's actual weekly call capacity rather than the default 0.5.
- **XGBoost / LightGBM** — would likely outperform Random Forest on this dataset given the mix of sparse one-hot features and continuous features.
- **Monthly retraining** — cease patterns shift. The model should be retrained as new data comes in rather than treated as a one-off.
