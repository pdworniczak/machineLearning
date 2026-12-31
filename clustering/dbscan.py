import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def main():
    iris = load_iris()
    X = StandardScaler().fit_transform(iris.data)
    model = DBSCAN(eps=0.8, min_samples=5)
    labels = model.fit_predict(X)
    projection = PCA(n_components=2).fit_transform(X)
    cluster_ids = sorted(np.unique(labels))
    cluster_count = len(cluster_ids) - int(-1 in cluster_ids)

    print(f"Clusters found: {cluster_count}")
    print(f"Noise examples: {(labels == -1).sum()}")
    print(f"Core examples: {len(model.core_sample_indices_)}")

    fig, ax = plt.subplots()
    for cluster_id in cluster_ids:
        points = projection[labels == cluster_id]
        if cluster_id == -1:
            ax.scatter(
                points[:, 0],
                points[:, 1],
                marker="x",
                color="black",
                label="Noise",
            )
        else:
            ax.scatter(
                points[:, 0],
                points[:, 1],
                label=f"Cluster {cluster_id}",
            )
    ax.set_xlabel("Principal component 1")
    ax.set_ylabel("Principal component 2")
    ax.set_title("DBSCAN clusters projected with PCA")
    ax.legend()
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
