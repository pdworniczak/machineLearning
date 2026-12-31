# Model evaluation and ensemble learning

These examples use scikit-learn to evaluate classifiers, tune their parameters, and combine models. Most use the built-in Breast Cancer Wisconsin dataset; the metrics example creates an imbalanced binary dataset to show why accuracy alone can be misleading. The examples require scikit-learn 1.10 or later, whose logistic regression API uses `alpha` for regularization.

## Model evaluation and tuning

- [cross_validation.py](./cross_validation.py) evaluates a scaled logistic regression model with stratified five-fold cross-validation.
- [learning_validation_curves.py](./learning_validation_curves.py) plots learning and validation curves to help diagnose underfitting and overfitting.
- [hyperparameter_search.py](./hyperparameter_search.py) compares grid search, randomized search, successive halving, and nested cross-validation for an RBF support vector machine. Successive halving uses scikit-learn's experimental search API.
- [classification_metrics.py](./classification_metrics.py) reports balanced accuracy, precision, recall, F1, and ROC AUC, and plots an ROC curve. The synthetic dataset is imbalanced, and the logistic regression model uses balanced class weights.

Pipelines keep scaling inside cross-validation and hyperparameter search, so each fold learns preprocessing only from its training portion.

## Ensemble learning

- [majority_voting.py](./majority_voting.py) combines logistic regression, k-nearest neighbors, and a decision tree with soft voting.
- [bagging.py](./bagging.py) compares one decision tree with a bootstrap aggregation ensemble of trees.
- [ada_boost.py](./ada_boost.py) combines shallow decision trees sequentially, increasing focus on examples that earlier learners misclassified.
- [gradient_boosting.py](./gradient_boosting.py) trains trees sequentially to reduce the remaining classification loss.
- [xgboost_classifier.py](./xgboost_classifier.py) demonstrates XGBoost as an optional gradient-boosting implementation.

The examples use fixed random seeds and stratified train/test splits where applicable. Scores on a single small dataset are instructional examples, not guarantees of performance on other data.

## Setup and run

From the repository root:

```bash
python3 -m venv modelEvaluationAndEnsembles/.venv
modelEvaluationAndEnsembles/.venv/bin/python -m pip install -r modelEvaluationAndEnsembles/requirements.txt
modelEvaluationAndEnsembles/.venv/bin/python -m modelEvaluationAndEnsembles.cross_validation
modelEvaluationAndEnsembles/.venv/bin/python -m modelEvaluationAndEnsembles.learning_validation_curves
modelEvaluationAndEnsembles/.venv/bin/python -m modelEvaluationAndEnsembles.hyperparameter_search
modelEvaluationAndEnsembles/.venv/bin/python -m modelEvaluationAndEnsembles.classification_metrics
modelEvaluationAndEnsembles/.venv/bin/python -m modelEvaluationAndEnsembles.majority_voting
modelEvaluationAndEnsembles/.venv/bin/python -m modelEvaluationAndEnsembles.bagging
modelEvaluationAndEnsembles/.venv/bin/python -m modelEvaluationAndEnsembles.ada_boost
modelEvaluationAndEnsembles/.venv/bin/python -m modelEvaluationAndEnsembles.gradient_boosting
```

To run the optional XGBoost example, install its separate dependency and run it in the same environment:

```bash
modelEvaluationAndEnsembles/.venv/bin/python -m pip install -r modelEvaluationAndEnsembles/requirements-xgboost.txt
modelEvaluationAndEnsembles/.venv/bin/python -m modelEvaluationAndEnsembles.xgboost_classifier
```
