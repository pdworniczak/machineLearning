# Clustering

These examples group unlabeled Iris observations using scikit-learn. The flower species are not given to the clustering models; cluster IDs do not inherently correspond to species names.

## k-means

[k_means.py](./k_means.py) compares within-cluster sum of squares and silhouette scores across candidate cluster counts, then draws a silhouette plot for three clusters. Feature scaling is important because k-means uses distances.

## Hierarchical clustering

[hierarchical_clustering.py](./hierarchical_clustering.py) fits agglomerative clustering with complete linkage and plots a truncated dendrogram. The dendrogram summarizes how groups merge as the allowed distance increases.

## DBSCAN

[dbscan.py](./dbscan.py) groups dense regions and marks observations that do not belong to a dense group as noise. Its result depends on the distance threshold (`eps`) and the minimum number of neighbors (`min_samples`); the plot uses PCA only to show the four-dimensional data in two dimensions.

## Setup and run

From the repository root:

```bash
python3 -m venv clustering/.venv
clustering/.venv/bin/python -m pip install -r clustering/requirements.txt
clustering/.venv/bin/python -m clustering.k_means
clustering/.venv/bin/python -m clustering.hierarchical_clustering
clustering/.venv/bin/python -m clustering.dbscan
```
