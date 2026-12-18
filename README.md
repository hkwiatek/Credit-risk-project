# Credit Risk Modelling - Home Credit Default Risk

A model that estimates the probability that a loan applicant will have problems repaying the loan (probability of
default, PD). It uses the Home Credit Default Risk dataset: the application form of about 307,000 clients and their
credit history from six additional tables.

## Results

Test set: 61,503 clients (20% of the data) that were not used for any decision during the project.

| Model | ROC AUC | Gini | KS | PR AUC |
|---|---|---|---|---|
| **XGBoost (final model)** | **0.792** | **0.583** | **0.444** | **0.297** |
| Logistic regression | 0.776 | 0.552 | 0.418 | 0.269 |
| Random forest | 0.771 | 0.542 | 0.414 | 0.259 |

- XGBoost is the best model. Its test AUC (0.792) is close to its cross-validation AUC (0.789), so the result is stable.
- The predicted PDs are well calibrated: the average predicted PD is 8.0% and the real default rate is 8.1%.
- Adding the client's credit history raised the AUC of XGBoost by 0.024. Hyperparameter tuning added only 0.004.

## Data

The data comes from the Kaggle competition
[Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk/data). It is not included in this
repository. To run the notebook, download the files from Kaggle and put them in the same folder as the notebook.

| File | What it contains |
|---|---|
| `application_train.csv` | The loan application: client data, income, loan amount and the target (`TARGET = 1` means payment difficulties) |
| `bureau.csv`, `bureau_balance.csv` | Loans the client has at other banks (Credit Bureau) and their monthly status |
| `previous_application.csv` | The client's previous applications at Home Credit |
| `POS_CASH_balance.csv` | Monthly balances of previous point-of-sale and cash loans |
| `installments_payments.csv` | Payment history of previous loans |
| `credit_card_balance.csv` | Monthly credit card balances |

Only about 8% of the clients defaulted, so accuracy is not a useful metric (a model that always predicts "no default"
gets 92%). The main metric is ROC AUC, also shown as Gini (2 * AUC - 1), which is the usual way to report it in credit
risk.

## Approach

1. **Train/test split first.** 20% of the data is set aside at the start. All statistics used later (medians, limits
   for extreme values) are calculated on the training part only.
2. **Data cleaning.** Each column with missing values has its own rule instead of one median for everything. For
   example, a missing car age for a client without a car is set to -1, and a missing occupation for pensioners becomes
   "Not working". For columns where the missing value itself may say something (like the external scores), a 0/1 flag
   is added.
3. **Exploratory analysis.** Correlations, distributions of the main features for good and bad clients, and the
   default rate per category.
4. **New features.** Ratios that a credit analyst would look at, for example credit / income and monthly instalment /
   income. Extreme values are capped at the 99.5th percentile and highly correlated features are removed.
5. **Adding the data sources one by one.** Logistic regression and XGBoost with fixed parameters, 3-fold
   cross-validation. Each table is aggregated to one row per client and added to the data, and the change in AUC is
   recorded.
6. **Hyperparameter tuning** on the final set of features: grid search for the logistic regression, randomized search
   for XGBoost and the random forest.
7. **One final evaluation on the test set:** ROC AUC, Gini, KS, PR AUC and a calibration curve.
8. **Most important features** of each model.

## What each data source added

Cross-validation ROC AUC after each step:

| Step | Logistic regression | XGBoost |
|---|---|---|
| External scores only (`EXT_SOURCE_1/2/3`) | 0.722 | - |
| Application form | 0.748 | 0.761 |
| + Credit Bureau | 0.752 | 0.769 |
| + Previous applications | 0.762 | 0.775 |
| + POS and cash loans | 0.766 | 0.779 |
| + Instalment payments | 0.771 | 0.783 |
| + Credit cards | 0.773 | 0.785 |
| After tuning | 0.774 | 0.789 |

Every table improved both models. Previous applications, the Credit Bureau and instalment payments helped the most,
credit cards the least.

## Main findings

- The external credit scores (`EXT_SOURCE_2` and `EXT_SOURCE_3`) are the strongest features in all three models.
- The next most important group is the client's repayment history: refused previous applications, late and underpaid
  instalments, and debt at other banks.
- XGBoost is better than the logistic regression by about 0.016 AUC, because it can capture non-linear effects and
  interactions between features. The logistic regression is still a good, easy to explain benchmark.
- The random forest is slightly worse than the logistic regression, and its probabilities are pushed towards the middle
  (it underestimates the risk of the riskiest clients). Boosting works better here than averaging independent trees.


## How to run

Tested with Python 3.13.

```bash
pip install -r requirements.txt
jupyter notebook
```

Download the data from Kaggle (see Data), put the CSV files next to the notebook and run all cells. The full run
takes about 1.5-2 hours on a laptop with 8 CPU cores and 16 GB of RAM. Most of this time is the hyperparameter tuning.

## Tools

Python, pandas, NumPy, scikit-learn, XGBoost, matplotlib, seaborn, Jupyter.
