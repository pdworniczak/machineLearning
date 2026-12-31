# Regression

These examples predict continuous values. They use scikit-learn's built-in Diabetes dataset when a real dataset is useful, and small synthetic datasets to make outliers and nonlinear relationships easy to see.

## Linear and robust regression

- [linear_regression.py](./linear_regression.py) compares a small batch gradient-descent regressor with scikit-learn's ordinary least-squares `LinearRegression` on the BMI feature of the Diabetes dataset.
- [robust_regression.py](./robust_regression.py) adds deliberate outliers to synthetic linear data and uses RANSAC to fit a line from the inliers.

## Regularization and nonlinear models

- [regularized_regression.py](./regularized_regression.py) compares ordinary least squares with Ridge (L2) and Lasso (L1) regression on the Diabetes dataset. Lasso can drive some coefficients to zero.
- [polynomial_regression.py](./polynomial_regression.py) adds degree-2 polynomial features to model a nonlinear synthetic relationship.
- [tree_regression.py](./tree_regression.py) compares a decision tree regressor with a random forest regressor and reports the forest's feature importances.

The scripts use fixed random seeds and evaluate on held-out data when applicable. Scores from the built-in or synthetic data are demonstrations, not performance guarantees for other regression tasks.

## Setup and run

From the repository root:

```bash
python3 -m venv regression/.venv
regression/.venv/bin/python -m pip install -r regression/requirements.txt
regression/.venv/bin/python -m regression.linear_regression
regression/.venv/bin/python -m regression.robust_regression
regression/.venv/bin/python -m regression.regularized_regression
regression/.venv/bin/python -m regression.polynomial_regression
regression/.venv/bin/python -m regression.tree_regression
```
