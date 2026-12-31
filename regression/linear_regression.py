import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class BatchGradientDescentRegressor:
    def __init__(self, eta=0.05, n_iter=500):
        self.eta = eta
        self.n_iter = n_iter
        self.weights_ = np.array([])
        self.cost_ = []

    def fit(self, X, y):
        X_with_bias = np.column_stack((np.ones(X.shape[0]), X))
        self.weights_ = np.zeros(X_with_bias.shape[1])
        self.cost_ = []

        for _ in range(self.n_iter):
            errors = y - X_with_bias @ self.weights_
            self.weights_ += self.eta * X_with_bias.T @ errors / X.shape[0]
            self.cost_.append(0.5 * np.mean(errors**2))

        return self

    def predict(self, X):
        X_with_bias = np.column_stack((np.ones(X.shape[0]), X))
        return X_with_bias @ self.weights_


def main():
    diabetes = load_diabetes()
    feature_index = diabetes.feature_names.index("bmi")
    X = diabetes.data[:, [feature_index]]
    y = diabetes.target
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=1,
    )

    feature_scaler = StandardScaler()
    target_scaler = StandardScaler()
    X_train_scaled = feature_scaler.fit_transform(X_train)
    X_test_scaled = feature_scaler.transform(X_test)
    y_train_scaled = target_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()

    gradient_descent = BatchGradientDescentRegressor().fit(
        X_train_scaled,
        y_train_scaled,
    )
    gradient_predictions = target_scaler.inverse_transform(
        gradient_descent.predict(X_test_scaled).reshape(-1, 1)
    ).ravel()

    least_squares = LinearRegression().fit(X_train, y_train)
    least_squares_predictions = least_squares.predict(X_test)

    print(
        "Batch gradient descent test MSE: "
        f"{mean_squared_error(y_test, gradient_predictions):.2f}"
    )
    print(
        "Batch gradient descent test R^2: "
        f"{r2_score(y_test, gradient_predictions):.3f}"
    )
    print(
        "Scikit-learn linear regression test MSE: "
        f"{mean_squared_error(y_test, least_squares_predictions):.2f}"
    )
    print(
        "Scikit-learn linear regression test R^2: "
        f"{r2_score(y_test, least_squares_predictions):.3f}"
    )

    order = np.argsort(X_test[:, 0])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].scatter(X_test[:, 0], y_test, alpha=0.7, label="Test examples")
    axes[0].plot(
        X_test[order, 0],
        least_squares_predictions[order],
        color="black",
        label="Least-squares fit",
    )
    axes[0].plot(
        X_test[order, 0],
        gradient_predictions[order],
        linestyle="--",
        label="Gradient descent fit",
    )
    axes[0].set_xlabel("Body mass index feature")
    axes[0].set_ylabel("Disease progression measure")
    axes[0].legend()

    axes[1].plot(range(1, len(gradient_descent.cost_) + 1), gradient_descent.cost_)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Half mean squared error")
    axes[1].set_title("Batch gradient descent cost")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
