from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


def main():
    cancer = load_breast_cancer()
    X_train, X_test, y_train, y_test = train_test_split(
        cancer.data,
        cancer.target,
        test_size=0.25,
        random_state=1,
        stratify=cancer.target,
    )

    model = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=1,
        random_state=1,
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(f"Number of boosting stages: {len(model.estimators_)}")
    print(f"Gradient boosting test accuracy: {accuracy_score(y_test, predictions):.3f}")


if __name__ == "__main__":
    main()
