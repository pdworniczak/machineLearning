from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main():
    cancer = load_breast_cancer()
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(alpha=1.0, max_iter=2000, random_state=1)),
        ]
    )
    cross_validation = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=1,
    )
    scores = cross_val_score(
        model,
        cancer.data,
        cancer.target,
        cv=cross_validation,
        scoring="accuracy",
        n_jobs=1,
    )

    print(f"Fold accuracies: {scores.round(3)}")
    print(f"Mean accuracy: {scores.mean():.3f}")
    print(f"Standard deviation: {scores.std():.3f}")


if __name__ == "__main__":
    main()
