# Predicting death after heart failure, with models written from scratch

Can routine clinical numbers predict which heart failure patients die during follow-up? I built logistic regression and gradient boosting by hand in numpy (no scikit-learn), evaluated them with repeated cross-validation, and checked calibration.

## Data

UCI Heart Failure Clinical Records: 299 patients, 96 deaths (32%). Source: https://archive.ics.uci.edu/dataset/519/heart+failure+clinical+records . The file is in `data/`.

## What I did

- Left out the `time` column. It is the follow-up period, and patients who died early have short follow-up, so it gives away the outcome. Including it lifts the logistic AUC from 0.76 to 0.87 (`data/leakage_check.csv`), which looks great and means nothing for a real prediction.
- Logistic regression with L2 penalty, fitted with Newton's method.
- Gradient boosting with depth-2 trees and log loss, 60 rounds, learning rate 0.1.
- Repeated stratified 5-fold cross-validation: 10 repeats for the logistic models, 5 for boosting (it is slower). Every prediction comes from a model that never saw that patient.
- Metrics: AUC, Brier score, calibration by fifths of predicted risk, and a bootstrap interval for the AUC.

## Results

| Model | AUC | Brier |
|---|---|---|
| Base rate only | 0.495 | 0.218 |
| Logistic, ejection fraction + serum creatinine | 0.754 | 0.181 |
| Logistic, all 11 features | 0.762 | 0.177 |
| Gradient boosting, all 11 features | 0.780 | 0.171 |

- Two numbers do most of the work. A model with only ejection fraction and serum creatinine gets AUC 0.754, within 0.01 of the all-feature logistic model.
- Boosting is a little better (0.780), but with 299 patients the bootstrap 95% interval on the logistic AUC is 0.71 to 0.82, so I would not call the gap real.
- In the logistic model, lower ejection fraction (odds ratio 0.50 per standard deviation higher), higher serum creatinine (1.80), older age (1.77) and lower serum sodium (0.79) go with higher risk. Smoking, diabetes and sex show almost nothing here.

![auc](figures/model_auc.png)
![calibration](figures/calibration.png)

## Limits

- One hospital cohort of 299 patients. No outside validation set, so the numbers will likely be lower on a new population.
- Odds ratios are associations. I am not claiming any of these features cause death.
- Follow-up is variable and I treat death as a yes/no outcome. Survival methods (project 7) use the follow-up time properly.
- Boosting is my own simple implementation with fixed settings. I did not tune it, to avoid fooling myself on 299 rows.

## Run it

```
pip install numpy pandas matplotlib
python src/analyze.py
```
