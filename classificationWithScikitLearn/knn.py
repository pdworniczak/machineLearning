from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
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
            ("classifier", KNeighborsClassifier(n_neighbors=5, p=2)),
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

    plot_decision_regions(
        model,
        X_test,
        y_test,
        iris.target_names,
        feature_names,
        "5-nearest neighbors decision regions",
    )


if __name__ == "__main__":
    main()
