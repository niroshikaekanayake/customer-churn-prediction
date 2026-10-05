# Customer Churn Prediction: XGBoost vs Multilayer Perceptron

Predicting which telecom customers are likely to leave, and checking honestly whether complex models are worth it compared with simple baselines.

> Course project (3rd-year Computer Science, AI course), later extended with baselines, repeated cross-validation, threshold tuning, and model explanation.

## Key findings

| | Result |
|---|---|
| **Baseline check** | Always predicting "stays" already gives **73.4% accuracy**. The models reach about 80%, so accuracy alone is misleading here. |
| **Simple vs complex** | A plain Logistic Regression is almost as good as XGBoost and the MLP (cross-validated ROC-AUC 0.847 vs 0.851 vs 0.844). |
| **XGBoost vs MLP** | Comparable, with a **small but fairly consistent edge for XGBoost** (better ROC-AUC in 13 of 15 cross-validation splits). |
| **Decision threshold** | Moving the cut-off from 0.5 to a tuned value raised recall (share of churners caught) by about **15-22 points**. For XGBoost, recall went from 0.505 to 0.727 and F1 from 0.571 to 0.639, at the cost of more false alarms. |
| **Main churn drivers** | Contract type, tenure (how long the customer has stayed) and internet service type. |

Full details, tables and limitations are in the [PDF report](report/Churn_Prediction_Report.pdf).

## Results (test set, 1,407 customers)

| Model | Setting | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Dummy | default 0.5 | 0.000 | 0.000 | 0.000 | 0.500 | 0.266 |
| Logistic Regression | default 0.5 | 0.648 | 0.572 | 0.608 | 0.836 | 0.623 |
| Logistic Regression | tuned threshold (0.33) | 0.532 | 0.730 | 0.616 | 0.836 | 0.623 |
| XGBoost | default 0.5 | 0.656 | 0.505 | 0.571 | 0.841 | 0.659 |
| XGBoost | tuned threshold (0.35) | 0.570 | 0.727 | **0.639** | 0.841 | 0.659 |
| MLP | default 0.5 | 0.641 | 0.572 | 0.605 | 0.836 | 0.633 |
| MLP | tuned threshold (0.26) | 0.503 | 0.794 | 0.616 | 0.836 | 0.633 |

The threshold was chosen using out-of-fold predictions on the **training** data only. The test set was used once, for the final evaluation.

## What the project does

1. **Data cleaning:** converts `TotalCharges` to numbers, removes 11 rows with blank values (7,032 customers remain), drops `customerID`.
2. **Split:** stratified 80/20 train/test split (`random_state=42`).
3. **Preprocessing:** `StandardScaler` for numeric columns and `OneHotEncoder` for categorical columns, inside a scikit-learn `Pipeline` (no information leaks from the test set).
4. **Baselines:** Dummy classifier and Logistic Regression.
5. **Tuning:** `RandomizedSearchCV` with 5-fold cross-validation for XGBoost (30 combinations) and the MLP (20 combinations), scored by ROC-AUC.
6. **Fair comparison:** 5-fold cross-validation repeated 3 times (15 splits) and a bootstrap on the test set to see how much differences could be due to chance.
7. **Threshold tuning:** picks the decision cut-off from training data instead of using the default 0.5.
8. **Evaluation:** accuracy, precision, recall, F1, ROC-AUC, PR-AUC, ROC and precision-recall curves, confusion matrices, calibration.
9. **Explainability:** permutation importance for both models.
10. **Business view:** total cost of mistakes under **assumed** costs (see note below).
11. **Saving:** the final pipeline and its threshold are saved with `joblib`.

## Important notes and limitations

- **Cost numbers are assumptions.** The business section assumes a missed churner costs 300 units and an unnecessary retention offer costs 30 units. These are illustrative values, not real company figures.
- **One public, historical dataset.** Results may not hold for any real company today. A model like this should be re-validated on current company data.
- **No time-based split.** Customers were split randomly, not by time, so real-world performance on future customers could be lower.
- **Small differences between models.** Other seeds, splits or wider tuning could change the ranking.
- **Feature importance is not causation,** and it does not show the direction of each effect.
- **No fairness check** across customer groups has been done.

## How to run

1. Download the dataset: the IBM sample **Telco Customer Churn** data (file `WA_Fn-UseC_-Telco-Customer-Churn.csv`), available on Kaggle.
2. Install the requirements:
   ```bash
   pip install -r requirements.txt
   ```
3. Open `Customer_Churn_prediction.ipynb` (Jupyter or Google Colab) and set `DATA_PATH` in the first code cell to where you saved the CSV.
4. Run all cells. The hyperparameter searches take a few minutes.

## Repository structure

```
.
├── Customer_Churn_prediction.ipynb    # full notebook with outputs
├── report/
│   └── Churn_Prediction_Report.pdf    # written report
├── requirements.txt
└── README.md
```

## Tools

Python, pandas, NumPy, scikit-learn, XGBoost, matplotlib, seaborn, joblib.

## Possible next steps

- Streamlit demo app that returns a churn probability for a customer
- SHAP plots to show the direction of each factor's effect
- Time-based evaluation and a fairness check
- Estimating whether retention offers actually change customer behaviour

## Dataset credit

Telco Customer Churn, an IBM sample dataset, publicly available on Kaggle.
