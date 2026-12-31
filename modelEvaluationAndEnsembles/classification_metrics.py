import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    RocCurveDisplay,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main():
    X, y = make_classification(
        n_samples=1000,
        n_features=10,
        n_informative=6,
        n_redundant=2,
        weights=[0.9, 0.1],
        random_state=1,
    )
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
                LogisticRegression(
                    alpha=1.0,
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=1,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    print(f"Test class counts: {y_test.tolist().count(0)} majority, {y_test.tolist().count(1)} minority")
    print("Confusion matrix (rows: true class, columns: predicted class):")
    print(confusion_matrix(y_test, predictions))
    print(f"Balanced accuracy: {balanced_accuracy_score(y_test, predictions):.3f}")
    print(f"Minority-class precision: {precision_score(y_test, predictions):.3f}")
    print(f"Minority-class recall: {recall_score(y_test, predictions):.3f}")
    print(f"Minority-class F1: {f1_score(y_test, predictions):.3f}")
    print(f"ROC AUC: {roc_auc_score(y_test, probabilities):.3f}")

    RocCurveDisplay.from_predictions(y_test, probabilities, name="Logistic regression")
    plt.title("ROC curve for an imbalanced binary classification task")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
