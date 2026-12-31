# Dimensionality reduction

These examples use scikit-learn to project the Iris dataset into two dimensions for visualization.

## Principal component analysis

[pca.py](./pca.py) uses PCA, an unsupervised method that finds directions capturing high variance in the features. The script standardizes all four Iris features, projects them onto two components, and reports the explained variance.

## Linear discriminant analysis

[lda.py](./lda.py) uses LDA as a supervised projection: it uses the species labels to find directions that separate classes. With three classes, at most two discriminant components are available.

## t-SNE

[tsne.py](./tsne.py) uses t-distributed stochastic neighbor embedding to visualize local neighborhoods in two dimensions. This nonlinear embedding is intended for visualization, not as a general-purpose transformation for unseen samples; its layout can change with data and parameter choices.

All three scripts use the complete Iris dataset for visualization rather than estimating predictive performance. Their two-dimensional plots should not be read as classification accuracy.

## Setup and run

From the repository root:

```bash
python3 -m venv dimensionalityReduction/.venv
dimensionalityReduction/.venv/bin/python -m pip install -r dimensionalityReduction/requirements.txt
dimensionalityReduction/.venv/bin/python -m dimensionalityReduction.pca
dimensionalityReduction/.venv/bin/python -m dimensionalityReduction.lda
dimensionalityReduction/.venv/bin/python -m dimensionalityReduction.tsne
```
