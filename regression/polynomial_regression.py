import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures


def main():
    random_generator = np.random.RandomState(1)
    X = np.linspace(-3, 3, 200).reshape(-1, 1)
    y = 0.8 * X[:, 0] ** 2 - 0.5 * X[:, 0] + 2
    y += random_generator.normal(0, 0.5, X.shape[0])
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=1,
    )

    linear_model = LinearRegression().fit(X_train, y_train)
    polynomial_model = make_pipeline(
        PolynomialFeatures(degree=2, include_bias=False),
        LinearRegression(),
    )
    polynomial_model.fit(X_train, y_train)
    linear_predictions = linear_model.predict(X_test)
    polynomial_predictions = polynomial_model.predict(X_test)

    print(f"Linear model test R^2: {r2_score(y_test, linear_predictions):.3f}")
    print(
        "Degree-2 polynomial model test R^2: "
        f"{r2_score(y_test, polynomial_predictions):.3f}"
    )

    order = np.argsort(X_test[:, 0])
    plt.scatter(X_test[:, 0], y_test, alpha=0.7, label="Test examples")
    plt.plot(
        X_test[order, 0],
        linear_predictions[order],
        label="Linear model",
    )
    plt.plot(
        X_test[order, 0],
        polynomial_predictions[order],
        label="Degree-2 polynomial model",
    )
    plt.xlabel("Synthetic feature")
    plt.ylabel("Synthetic target")
    plt.title("Polynomial regression")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
