from scipy.stats import loguniform
from sklearn.datasets import load_breast_cancer
from sklearn.experimental import enable_halving_search_cv
from sklearn.model_selection import (
    GridSearchCV,
    HalvingGridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def make_model():
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", SVC()),
        ]
    )


def main():
    cancer = load_breast_cancer()
    X_train, X_test, y_train, y_test = train_test_split(
        cancer.data,
        cancer.target,
        test_size=0.25,
        random_state=1,
        stratify=cancer.target,
    )
    cross_validation = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=1,
    )
    parameter_grid = {
        "classifier__C": [0.1, 1.0, 10.0],
        "classifier__gamma": ["scale", 0.1, 1.0],
    }

    grid_search = GridSearchCV(
        make_model(),
        parameter_grid,
        cv=cross_validation,
        scoring="accuracy",
        n_jobs=1,
    )
    grid_search.fit(X_train, y_train)
    print(f"Grid search best CV accuracy: {grid_search.best_score_:.3f}")
    print(f"Grid search best parameters: {grid_search.best_params_}")
    print(f"Grid search held-out test accuracy: {grid_search.score(X_test, y_test):.3f}")

    randomized_search = RandomizedSearchCV(
        make_model(),
        {
            "classifier__C": loguniform(1e-2, 1e2),
            "classifier__gamma": loguniform(1e-3, 1e1),
        },
        n_iter=12,
        cv=cross_validation,
        scoring="accuracy",
        random_state=1,
        n_jobs=1,
    )
    randomized_search.fit(X_train, y_train)
    print(f"Randomized search best CV accuracy: {randomized_search.best_score_:.3f}")
    print(f"Randomized search best parameters: {randomized_search.best_params_}")

    halving_search = HalvingGridSearchCV(
        make_model(),
        parameter_grid,
        factor=2,
        min_resources=100,
        cv=cross_validation,
        scoring="accuracy",
        n_jobs=1,
    )
    halving_search.fit(X_train, y_train)
    print(f"Successive halving best CV accuracy: {halving_search.best_score_:.3f}")
    print(f"Successive halving best parameters: {halving_search.best_params_}")

    nested_search = GridSearchCV(
        make_model(),
        parameter_grid,
        cv=cross_validation,
        scoring="accuracy",
        n_jobs=1,
    )
    nested_scores = cross_val_score(
        nested_search,
        X_train,
        y_train,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=2),
        scoring="accuracy",
        n_jobs=1,
    )
    print(f"Nested CV accuracies: {nested_scores.round(3)}")
    print(f"Nested CV mean accuracy: {nested_scores.mean():.3f}")


if __name__ == "__main__":
    main()
