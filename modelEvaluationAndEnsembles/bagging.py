from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import BaggingClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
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

    tree = DecisionTreeClassifier(random_state=1)
    bagging = BaggingClassifier(
        estimator=DecisionTreeClassifier(random_state=1),
        n_estimators=100,
        bootstrap=True,
        random_state=1,
        n_jobs=1,
    )
    tree.fit(X_train, y_train)
    bagging.fit(X_train, y_train)

    print(f"Single decision tree test accuracy: {accuracy_score(y_test, tree.predict(X_test)):.3f}")
    print(f"Bagging test accuracy: {accuracy_score(y_test, bagging.predict(X_test)):.3f}")


if __name__ == "__main__":
    main()
