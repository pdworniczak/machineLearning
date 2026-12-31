from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def main():
    cancer = load_breast_cancer()
    X_train, X_test, y_train, y_test = train_test_split(
        cancer.data,
        cancer.target,
        test_size=0.25,
        random_state=1,
        stratify=cancer.target,
    )

    estimators = [
        (
            "logistic",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "classifier",
                        LogisticRegression(alpha=1.0, max_iter=2000, random_state=1),
                    ),
                ]
            ),
        ),
        (
            "knn",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("classifier", KNeighborsClassifier(n_neighbors=5)),
                ]
            ),
        ),
        ("tree", DecisionTreeClassifier(max_depth=4, random_state=1)),
    ]
    ensemble = VotingClassifier(estimators=estimators, voting="soft")
    ensemble.fit(X_train, y_train)

    for name, estimator in estimators:
        estimator.fit(X_train, y_train)
        predictions = estimator.predict(X_test)
        print(f"{name} test accuracy: {accuracy_score(y_test, predictions):.3f}")

    predictions = ensemble.predict(X_test)
    print(f"Soft-voting test accuracy: {accuracy_score(y_test, predictions):.3f}")


if __name__ == "__main__":
    main()
