# Text classification and topic modeling

These examples demonstrate supervised and unsupervised text learning with scikit-learn. The sentiment examples use a small synthetic review dataset included in [sample_data.py](./sample_data.py); it demonstrates the APIs, not real-world performance.

## Sentiment classification

[sentiment_analysis.py](./sentiment_analysis.py) converts review text into TF-IDF features (term counts weighted by how informative a word is across documents) and trains logistic regression to predict positive or negative sentiment.

## Out-of-core learning

[out_of_core_learning.py](./out_of_core_learning.py) uses a stateless `HashingVectorizer` and `SGDClassifier.partial_fit` to learn from text in batches rather than requiring a full in-memory feature matrix.

## Topic modeling

[topic_modeling.py](./topic_modeling.py) applies latent Dirichlet allocation (LDA) to a small collection of original documents about cooking, travel, and technology. LDA is unsupervised and discovers groups of words that tend to appear together.

## Setup and run

From the repository root:

```bash
python3 -m venv textClassification/.venv
textClassification/.venv/bin/python -m pip install -r textClassification/requirements.txt
textClassification/.venv/bin/python -m textClassification.sentiment_analysis
textClassification/.venv/bin/python -m textClassification.out_of_core_learning
textClassification/.venv/bin/python -m textClassification.topic_modeling
```
