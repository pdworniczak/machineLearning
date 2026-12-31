from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .plotting import plot_projection


def main():
    iris = load_iris()
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=2)),
        ]
    )
    projection = model.fit_transform(iris.data)
    pca = model.named_steps["pca"]

    print(f"Explained variance ratio: {pca.explained_variance_ratio_.round(3)}")
    print(
        "Variance retained by two components: "
        f"{pca.explained_variance_ratio_.sum():.3f}"
    )
    plot_projection(
        projection,
        iris.target,
        iris.target_names,
        ("Principal component 1", "Principal component 2"),
        "Iris projected with PCA",
    )


if __name__ == "__main__":
    main()
