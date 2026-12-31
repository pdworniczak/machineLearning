from sklearn.datasets import load_iris
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from .plotting import plot_projection


def main():
    iris = load_iris()
    scaled_features = StandardScaler().fit_transform(iris.data)
    projection = TSNE(
        n_components=2,
        perplexity=30,
        init="pca",
        learning_rate="auto",
        max_iter=1000,
        random_state=1,
    ).fit_transform(scaled_features)

    plot_projection(
        projection,
        iris.target,
        iris.target_names,
        ("t-SNE component 1", "t-SNE component 2"),
        "Iris projected with t-SNE",
    )


if __name__ == "__main__":
    main()
