# Classification with scikit-learn

This topic group introduces classification with scikit-learn estimators. The examples predict one of three Iris species from petal length and petal width.

## Logistic regression

[logistic_regression.py](./logistic_regression.py) fits a linear classifier that estimates class probabilities. It reports test accuracy and a confusion matrix, prints probabilities for one test example, and plots decision regions.

## Support vector machine

[svm_rbf.py](./svm_rbf.py) uses a support vector classifier with a radial basis function (RBF) kernel. The kernel lets the model learn nonlinear decision boundaries. The script reports test accuracy, a confusion matrix, and the number of support vectors used for each class.

## Decision tree

[decision_tree.py](./decision_tree.py) learns a sequence of feature-threshold rules using Gini impurity to choose splits. Its `max_depth` setting limits the tree size to help control overfitting. The script prints the learned rules as well as test accuracy and a confusion matrix, and plots the decision regions.

## Random forest

[random_forest.py](./random_forest.py) combines predictions from 100 decision trees. Each tree is trained on a bootstrap sample and considers a random subset of features at each split. The script reports test accuracy, a confusion matrix, feature importances, and decision regions. Impurity-based feature importance is a useful teaching summary, not a causal explanation.

## k-nearest neighbors

[knn.py](./knn.py) predicts a class from the majority label among the five closest training examples, using Euclidean distance. It reports test accuracy and a confusion matrix, and plots decision regions. Since distance depends on feature scale, the example standardizes the features inside a pipeline.

All five scripts load scikit-learn's built-in Iris dataset and use a stratified train/test split. Logistic regression, SVM, and k-NN standardize the features inside a pipeline so the test data does not influence the learned scaling parameters. The tree and forest use original feature values; threshold-based tree splits do not require feature scaling.

## Setup and run

From the repository root:

```bash
python3 -m venv classificationWithScikitLearn/.venv
classificationWithScikitLearn/.venv/bin/python -m pip install -r classificationWithScikitLearn/requirements.txt
classificationWithScikitLearn/.venv/bin/python -m classificationWithScikitLearn.logistic_regression
classificationWithScikitLearn/.venv/bin/python -m classificationWithScikitLearn.svm_rbf
classificationWithScikitLearn/.venv/bin/python -m classificationWithScikitLearn.decision_tree
classificationWithScikitLearn/.venv/bin/python -m classificationWithScikitLearn.random_forest
classificationWithScikitLearn/.venv/bin/python -m classificationWithScikitLearn.knn
```

Iris is a small, clean teaching dataset; results on it should not be treated as evidence of performance on a real-world task.