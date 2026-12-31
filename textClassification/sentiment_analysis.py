from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .sample_data import REVIEWS, SENTIMENTS


def main():
    X_train, X_test, y_train, y_test = train_test_split(
        REVIEWS,
        SENTIMENTS,
        test_size=0.25,
        random_state=1,
        stratify=SENTIMENTS,
    )
    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")),
            (
                "classifier",
                LogisticRegression(alpha=1.0, max_iter=1000, random_state=1),
            ),
        ]
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    print(
        "Test accuracy on the small demonstration set: "
        f"{accuracy_score(y_test, predictions):.3f}"
    )

    examples = [
        "A great, enjoyable movie with excellent performances.",
        "A bad, boring movie with poor performances.",
    ]
    for text, prediction in zip(examples, model.predict(examples)):
        sentiment = "positive" if prediction == 1 else "negative"
        print(f"{sentiment}: {text}")


if __name__ == "__main__":
    main()
