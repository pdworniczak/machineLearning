import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler


def main():
    iris = load_iris(as_frame=True)
    X_train, X_test = train_test_split(
        iris.data,
        test_size=0.25,
        random_state=1,
    )

    scalers = {
        "StandardScaler": StandardScaler(),
        "MinMaxScaler": MinMaxScaler(),
    }

    for name, scaler in scalers.items():
        scaled_train = scaler.fit_transform(X_train)
        scaled_test = scaler.transform(X_test)
        print(f"{name}")
        print(f"  Training feature means: {scaled_train.mean(axis=0).round(2)}")
        print(
            "  Training feature minima: "
            f"{scaled_train.min(axis=0).round(2)}"
        )
        print(
            "  Training feature maxima: "
            f"{scaled_train.max(axis=0).round(2)}"
        )
        print("  First transformed test example:")
        print(pd.Series(scaled_test[0].round(2), index=iris.feature_names))


if __name__ == "__main__":
    main()
