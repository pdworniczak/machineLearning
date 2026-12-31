import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.metrics import silhouette_samples, silhouette_score
from sklearn.preprocessing import StandardScaler


def main():
    iris = load_iris()
    X = StandardScaler().fit_transform(iris.data)
    cluster_counts = range(1, 11)
    inertias = []
    silhouette_scores = []

    for cluster_count in cluster_counts:
        model = KMeans(
            n_clusters=cluster_count,
            n_init=10,
            random_state=1,
        )
        labels = model.fit_predict(X)
        inertias.append(model.inertia_)
        if cluster_count >= 2:
            silhouette_scores.append(silhouette_score(X, labels))

    final_model = KMeans(n_clusters=3, n_init=10, random_state=1)
    labels = final_model.fit_predict(X)
    sample_scores = silhouette_samples(X, labels)
    average_score = silhouette_score(X, labels)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(list(cluster_counts), inertias, marker="o")
    axes[0].set_xlabel("Number of clusters")
    axes[0].set_ylabel("Within-cluster sum of squares")
    axes[0].set_title("Elbow method")

    axes[1].plot(range(2, 11), silhouette_scores, marker="o")
    axes[1].set_xlabel("Number of clusters")
    axes[1].set_ylabel("Mean silhouette score")
    axes[1].set_title("Silhouette score")

    lower_bound = 10
    for cluster_id in range(3):
        cluster_scores = np.sort(sample_scores[labels == cluster_id])
        upper_bound = lower_bound + cluster_scores.size
        axes[2].fill_betweenx(
            np.arange(lower_bound, upper_bound),
            0,
            cluster_scores,
            alpha=0.7,
        )
        axes[2].text(-0.08, (lower_bound + upper_bound) / 2, str(cluster_id))
        lower_bound = upper_bound + 10
    axes[2].axvline(average_score, color="red", linestyle="--")
    axes[2].set_xlim(-0.1, 1)
    axes[2].set_yticks([])
    axes[2].set_xlabel("Silhouette coefficient")
    axes[2].set_ylabel("Cluster")
    axes[2].set_title("Silhouette plot for k=3")

    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
