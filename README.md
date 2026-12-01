# KKBOX churn prediction

> Work in progress.

Predicting which subscribers of KKBOX (a Taiwanese music streaming service) will churn, using the data from the Kaggle competition [WSDM - KKBox's Churn Prediction Challenge](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge).

## Context and objective

A client churns when they do not renew their subscription within 30 days after it expires. The goal is twofold:

- **Prediction:** estimate each client's probability of churning;
- **Inference:** understand which behaviours are associated with churn (subscription history, payment, listening activity).


## Data

The data are not included in this repository (several GB). To reproduce the analysis:

1. Download the files from the [Kaggle data page](https://www.kaggle.com/competitions/kkbox-churn-prediction-challenge/data): `train_v2`, `members_v3`, `transactions`, `transactions_v2`, `user_logs`, `user_logs_v2` (and `sample_submission_v2`).
2. Unzip them into a `KKBOX_Data/` folder at the root of the project.
3. Run `01_prepare_data.py`, which converts the CSV files to Parquet (and deletes the CSV files to save disk space).

## Project structure

```
kkbox-churn/
├── KKBOX_Data/              # Kaggle data (ignored by Git)
├── KKBOX_Scripts/
│   ├── config.py            # paths and cutoff date
│   ├── clean_views.py       # cleaned DuckDB views (train, members, transactions, user_logs)
│   ├── 01_prepare_data.py   # CSV -> Parquet conversion
│   ├── 02_explore_data.py   # data exploration and cleaning decisions
│   └── 03_build_features.py # features (one row per client)
└── README.md
```

## Approach

- **SQL with DuckDB** directly on the Parquet files (transactions: ~23M rows; user logs: several hundred million rows), with pandas for the final dataset.
- **No data leakage:** clients in `train_v2` have subscriptions expiring in March 2017, so features only use data up to the cutoff date (2017-02-28).
- **Documented cleaning:** each decision (values set to NULL, rows kept) is justified in `02_explore_data.py` and `03_build_features.py` with an Observation / Decision / Rationale block.


## Status

- [x] Data conversion and exploration
- [x] Cleaned views
- [x] Membership and transaction features
- [ ] Add a description of variables created in the README
- [ ] Create a list of needed packages
- [x] Handling of missing values in the final dataset
- [ ] Listening features (user logs)
- [ ] Logistic regression (inference and temporal validation)
- [ ] Gradient boosting
