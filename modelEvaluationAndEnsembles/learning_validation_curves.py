import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    StratifiedKFold,
    learning_curve,
    validation_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def make_model():
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(alpha=1.0, max_iter=2000, random_state=1)),
        ]
    )


def main():
    cancer = load_breast_cancer()
    cross_validation = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=1,
    )

    train_sizes, train_scores, validation_scores = learning_curve(
        make_model(),
        cancer.data,
        cancer.target,
        train_sizes=np.linspace(0.1, 1.0, 5),
        cv=cross_validation,
        scoring="accuracy",
        n_jobs=1,
    )
    c_values = np.logspace(-3, 3, 7)
    train_scores_by_c, validation_scores_by_c = validation_curve(
        make_model(),
        cancer.data,
        cancer.target,
        param_name="classifier__alpha",
        param_range=c_values,
        cv=cross_validation,
        scoring="accuracy",
        n_jobs=1,
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for scores, label in (
        (train_scores, "Training"),
        (validation_scores, "Cross-validation"),
    ):
        axes[0].plot(train_sizes, scores.mean(axis=1), marker="o", label=label)
    axes[0].set_xlabel("Number of training examples")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_title("Learning curve")
    axes[0].legend()

    for scores, label in (
        (train_scores_by_c, "Training"),
        (validation_scores_by_c, "Cross-validation"),
    ):
        axes[1].semilogx(c_values, scores.mean(axis=1), marker="o", label=label)
    axes[1].set_xlabel("Regularization strength alpha")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Validation curve")
    axes[1].legend()

    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
