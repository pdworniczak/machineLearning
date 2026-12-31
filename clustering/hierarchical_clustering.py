import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler


def main():
    iris = load_iris()
    X = StandardScaler().fit_transform(iris.data)
    model = AgglomerativeClustering(n_clusters=3, linkage="complete")
    labels = model.fit_predict(X)

    linkage_matrix = linkage(X, method="complete")
    print("Agglomerative cluster sizes:")
    for cluster_id, count in enumerate(np.bincount(labels)):
        print(f"  Cluster {cluster_id}: {count}")

    plt.figure(figsize=(10, 5))
    dendrogram(
        linkage_matrix,
        truncate_mode="lastp",
        p=20,
        show_leaf_counts=True,
    )
    plt.xlabel("Merged observations or groups")
    plt.ylabel("Complete-linkage distance")
    plt.title("Hierarchical clustering dendrogram")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
