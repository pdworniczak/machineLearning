from sklearn.datasets import load_breast_cancer
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def make_classifier():
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(alpha=1.0, max_iter=2000, random_state=1),
            ),
        ]
    )


def main():
    cancer = load_breast_cancer(as_frame=True)
    X_train, X_test, y_train, y_test = train_test_split(
        cancer.data,
        cancer.target,
        test_size=0.25,
        random_state=1,
        stratify=cancer.target,
    )

    selector = SequentialFeatureSelector(
        estimator=make_classifier(),
        n_features_to_select=5,
        direction="forward",
        scoring="accuracy",
        cv=5,
        n_jobs=1,
    )
    selector.fit(X_train, y_train)

    selected_features = X_train.columns[selector.get_support()]
    X_train_selected = selector.transform(X_train)
    X_test_selected = selector.transform(X_test)
    classifier = make_classifier()
    classifier.fit(X_train_selected, y_train)
    predictions = classifier.predict(X_test_selected)

    print(f"Selected {len(selected_features)} of {X_train.shape[1]} features:")
    for feature in selected_features:
        print(f"  {feature}")
    print(
        "Test accuracy with selected features: "
        f"{accuracy_score(y_test, predictions):.3f}"
    )


if __name__ == "__main__":
    main()
