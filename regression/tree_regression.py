from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor


def main():
    diabetes = load_diabetes()
    X_train, X_test, y_train, y_test = train_test_split(
        diabetes.data,
        diabetes.target,
        test_size=0.25,
        random_state=1,
    )
    models = {
        "Decision tree": DecisionTreeRegressor(max_depth=3, random_state=1),
        "Random forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=3,
            random_state=1,
            n_jobs=1,
        ),
    }

    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        print(
            f"{name}: MSE={mean_squared_error(y_test, predictions):.2f}, "
            f"R^2={r2_score(y_test, predictions):.3f}"
        )
        if name == "Random forest":
            important_indices = model.feature_importances_.argsort()[::-1][:5]
            print("  Top feature importances:")
            for index in important_indices:
                print(
                    f"    {diabetes.feature_names[index]}: "
                    f"{model.feature_importances_[index]:.3f}"
                )


if __name__ == "__main__":
    main()
