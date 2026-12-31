import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from .sample_data import REVIEWS, SENTIMENTS


def main():
    X_train, X_test, y_train, y_test = train_test_split(
        REVIEWS,
        SENTIMENTS,
        test_size=0.25,
        random_state=1,
        stratify=SENTIMENTS,
    )
    y_train = np.asarray(y_train)
    vectorizer = HashingVectorizer(
        n_features=2**12,
        alternate_sign=False,
        stop_words="english",
    )
    classifier = SGDClassifier(
        loss="log_loss",
        alpha=1e-4,
        random_state=1,
    )
    classes = np.unique(y_train)
    batch_size = 8
    batch_count = 0

    random_generator = np.random.RandomState(1)
    for _ in range(10):
        order = random_generator.permutation(len(X_train))
        for start in range(0, len(X_train), batch_size):
            batch_indices = order[start : start + batch_size]
            batch_texts = [X_train[index] for index in batch_indices]
            batch_features = vectorizer.transform(batch_texts)
            batch_labels = y_train[batch_indices]
            if batch_count == 0:
                classifier.partial_fit(batch_features, batch_labels, classes=classes)
            else:
                classifier.partial_fit(batch_features, batch_labels)
            batch_count += 1

    predictions = classifier.predict(vectorizer.transform(X_test))
    print(f"Training batches processed across 10 epochs: {batch_count}")
    print(f"Test accuracy: {accuracy_score(y_test, predictions):.3f}")


if __name__ == "__main__":
    main()
