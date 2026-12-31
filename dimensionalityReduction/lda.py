from sklearn.datasets import load_iris
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .plotting import plot_projection


def main():
    iris = load_iris()
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("lda", LinearDiscriminantAnalysis(n_components=2)),
        ]
    )
    projection = model.fit_transform(iris.data, iris.target)
    lda = model.named_steps["lda"]

    print(f"Explained variance ratio: {lda.explained_variance_ratio_.round(3)}")
    plot_projection(
        projection,
        iris.target,
        iris.target_names,
        ("Linear discriminant 1", "Linear discriminant 2"),
        "Iris projected with LDA",
    )


if __name__ == "__main__":
    main()
