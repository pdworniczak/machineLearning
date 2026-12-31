from sklearn.datasets import load_diabetes
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main():
    diabetes = load_diabetes()
    X_train, X_test, y_train, y_test = train_test_split(
        diabetes.data,
        diabetes.target,
        test_size=0.25,
        random_state=1,
    )
    models = {
        "Linear regression": LinearRegression(),
        "Ridge (L2)": Ridge(alpha=10.0),
        "Lasso (L1)": Lasso(alpha=1.0, max_iter=10000),
    }

    for name, estimator in models.items():
        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("regressor", estimator),
            ]
        )
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        print(
            f"{name}: MSE={mean_squared_error(y_test, predictions):.2f}, "
            f"R^2={r2_score(y_test, predictions):.3f}"
        )
        if name == "Lasso (L1)":
            nonzero = (model.named_steps["regressor"].coef_ != 0).sum()
            print(f"  Nonzero coefficients: {nonzero} of {X_train.shape[1]}")


if __name__ == "__main__":
    main()
