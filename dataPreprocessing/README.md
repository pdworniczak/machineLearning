# Data preprocessing

These examples demonstrate preparing tabular data for machine learning with pandas and scikit-learn. They use built-in or small synthetic datasets and show fitting preprocessing steps only on training data when a train/test split is used.

## Imputing missing values

[imputing_missing_values.py](./imputing_missing_values.py) uses a small synthetic dataset of numeric measurements. It counts missing values, splits the rows into training and test sets, learns median values from the training set with scikit-learn's `SimpleImputer`, and applies those medians to both sets. Fitting the imputer only on training data prevents information from the test set from leaking into preprocessing.

Median imputation is a simple choice for numeric features and is less affected by extreme values than mean imputation. This example does not cover categorical features, for which a different strategy is needed.

## Encoding categorical features

[categorical_encoding.py](./categorical_encoding.py) encodes an ordered `size` feature with `OrdinalEncoder` and an unordered `color` feature with `OneHotEncoder`. It also demonstrates how the one-hot encoder handles a category it did not see during fitting.

## Scaling features

[feature_scaling.py](./feature_scaling.py) compares `StandardScaler` and `MinMaxScaler` on the Iris features. Both scalers are fitted on the training data and then applied to held-out test data.

## Selecting features

[feature_selection.py](./feature_selection.py) uses forward sequential feature selection with logistic regression on the Breast Cancer Wisconsin dataset. Scaling is part of the estimator used during cross-validation, and the final accuracy is measured on a separate test set.

## Setup and run

From the repository root:

```bash
python3 -m venv dataPreprocessing/.venv
dataPreprocessing/.venv/bin/python -m pip install -r dataPreprocessing/requirements.txt
dataPreprocessing/.venv/bin/python -m dataPreprocessing.imputing_missing_values
dataPreprocessing/.venv/bin/python -m dataPreprocessing.categorical_encoding
dataPreprocessing/.venv/bin/python -m dataPreprocessing.feature_scaling
dataPreprocessing/.venv/bin/python -m dataPreprocessing.feature_selection
```
