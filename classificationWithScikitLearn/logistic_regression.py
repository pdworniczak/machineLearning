from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from .plotting import plot_decision_regions


def main():
    iris = load_iris()
    feature_indices = [2, 3]
    feature_names = [iris.feature_names[index] for index in feature_indices]
    X = iris.data[:, feature_indices]
    y = iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=1,
        stratify=y,
    )

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(alpha=1.0, max_iter=1000, random_state=1),
            ),
        ]
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(f"Test accuracy: {accuracy_score(y_test, predictions):.3f}")
    print(
        "Confusion matrix (rows: true class, columns: predicted class; "
        f"class order: {', '.join(iris.target_names)}):"
    )
    print(confusion_matrix(y_test, predictions))

    probabilities = model.predict_proba(X_test[:1])[0]
    print(f"Class probabilities for the first test example: {probabilities}")
    print(f"Class order: {iris.target_names}")

    plot_decision_regions(
        model,
        X_test,
        y_test,
        iris.target_names,
        feature_names,
        "Logistic regression decision regions",
    )


if __name__ == "__main__":
    main()
