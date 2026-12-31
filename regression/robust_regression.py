import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression, RANSACRegressor
from sklearn.metrics import mean_squared_error


def main():
    random_generator = np.random.RandomState(1)
    X = np.linspace(-3, 3, 200).reshape(-1, 1)
    y = 2.5 * X[:, 0] + 4 + random_generator.normal(0, 8, X.shape[0])
    outlier_indices = random_generator.choice(X.shape[0], size=12, replace=False)
    y[outlier_indices] += random_generator.choice(
        [-1, 1],
        size=outlier_indices.size,
    ) * 80

    ordinary_least_squares = LinearRegression().fit(X, y)
    robust_model = RANSACRegressor(
        estimator=LinearRegression(),
        min_samples=0.5,
        residual_threshold=25,
        max_trials=100,
        random_state=1,
    )
    robust_model.fit(X, y)
    inliers = robust_model.inlier_mask_
    line = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)

    print(f"RANSAC inliers: {inliers.sum()} of {len(y)} examples")
    print(f"RANSAC outliers: {(~inliers).sum()} examples")
    inlier_predictions = robust_model.predict(X[inliers])
    inlier_mse = mean_squared_error(y[inliers], inlier_predictions)
    print(f"RANSAC inlier MSE: {inlier_mse:.2f}")
    print(
        "Ordinary least-squares slope: "
        f"{ordinary_least_squares.coef_[0]:.2f}"
    )
    print(
        "RANSAC slope: "
        f"{robust_model.estimator_.coef_[0]:.2f}"
    )

    plt.scatter(X[inliers, 0], y[inliers], label="RANSAC inliers")
    plt.scatter(X[~inliers, 0], y[~inliers], color="red", label="Detected outliers")
    plt.plot(line[:, 0], robust_model.predict(line), color="black", label="RANSAC fit")
    plt.xlabel("Synthetic feature")
    plt.ylabel("Synthetic target")
    plt.title("Robust regression with RANSAC")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
