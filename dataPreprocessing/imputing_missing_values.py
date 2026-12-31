import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split


def main():
    measurements = pd.DataFrame(
        {
            "temperature_c": [18, 20, float("nan"), 21, 24, 17, 22, float("nan")],
            "humidity_pct": [55, float("nan"), 61, 58, 66, 52, float("nan"), 63],
            "wind_speed_kmh": [8, 12, 10, float("nan"), 15, 7, 11, 9],
        }
    )

    print("Measurements with missing values:")
    print(measurements)
    print("\nMissing values per feature:")
    print(measurements.isna().sum())

    train_data, test_data = train_test_split(
        measurements,
        test_size=0.25,
        random_state=1,
    )

    imputer = SimpleImputer(strategy="median")
    train_imputed = pd.DataFrame(
        imputer.fit_transform(train_data),
        columns=measurements.columns,
        index=train_data.index,
    )
    test_imputed = pd.DataFrame(
        imputer.transform(test_data),
        columns=measurements.columns,
        index=test_data.index,
    )

    medians = pd.Series(imputer.statistics_, index=measurements.columns)
    print("\nMedians learned from training data:")
    print(medians)
    print("\nTraining rows after imputation:")
    print(train_imputed)
    print("\nTest rows before imputation:")
    print(test_data)
    print("\nTest rows after imputation:")
    print(test_imputed)


if __name__ == "__main__":
    main()
