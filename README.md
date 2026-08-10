# Lending Risk ANN

This project predicts whether a historical LendingClub loan was not fully paid. It keeps the neural-network idea from my original notebook, but uses a cleaner split and compares the ANN with simpler baselines.

## Dataset

The notebook downloads [OpenML dataset 43729](https://www.openml.org/d/43729), an active CC0 copy of historical LendingClub records. It contains 9,578 rows, 13 input features, and an imbalanced binary target.

No dataset is stored in this repository. On the first run, the notebook downloads the small ARFF file from OpenML and saves a CSV under the ignored `data/` directory.

## Approach

- Stratified train, validation, and test splits
- Training-only numeric imputation and scaling
- One-hot encoding for loan purpose
- Majority and class-weighted logistic-regression baselines
- A compact class-weighted Keras ANN with dropout and early stopping
- Validation-set threshold selection, followed by one final test evaluation

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook lending-risk-ann.ipynb
```

Internet access is needed on the first run. Python 3.11 or 3.12 is recommended.

## Results

On the untouched 1,916-row test set:

| Model | ROC AUC | PR AUC | F1 |
| --- | ---: | ---: | ---: |
| Majority baseline | 0.500 | 0.160 | 0.000 |
| Logistic regression | 0.684 | 0.306 | 0.341 |
| ANN | 0.680 | 0.297 | 0.333 |

The linear baseline slightly outperformed the ANN. That is useful evidence that a more complex model is not automatically better on a small tabular dataset. The notebook also saves the ANN learning curves, per-class report, and confusion matrix.

## Limitations

The dataset is a small historical sample and has no time field, so the random split does not test future-period drift. The model is not calibrated for financial decisions, does not audit fairness across protected groups, and must not be used to approve or reject loans.
